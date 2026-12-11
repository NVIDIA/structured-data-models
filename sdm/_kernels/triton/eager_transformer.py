# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fused inference kernels for normalization, rotary embeddings and MLPs."""

from __future__ import annotations

from typing import Any

import torch
import triton
import triton.language as tl
from torch import Tensor
from triton.language.extra.cuda import libdevice


_launchers: dict[tuple[Any, ...], Any] = {}


def _launch(
    kernel: Any,
    args: tuple[Any, ...],
    grid: tuple[int, ...],
    device: torch.device,
    **options: Any,
) -> None:
    signature = tuple(
        (arg.dtype, arg.device, arg.data_ptr() % 16)
        if isinstance(arg, Tensor)
        else arg
        for arg in args
    )
    key = (kernel, grid, signature, tuple(options.items()))
    with torch.cuda.device(device):
        launcher = _launchers.get(key)
        if launcher is not None:
            launcher(*args)
            return
        compiled = kernel[grid](*args, **options)
        if compiled is not None:
            if len(_launchers) >= 128:
                _launchers.pop(next(iter(_launchers)))
            _launchers[key] = compiled[(*grid, *(1,) * (3 - len(grid)))]


@triton.jit
def _row_offset(
    row,
    n1: tl.constexpr,
    n2: tl.constexpr,
    s0: tl.constexpr,
    s1: tl.constexpr,
    s2: tl.constexpr,
):
    return row // (n1 * n2) * s0 + row // n2 % n1 * s1 + row % n2 * s2


def layout(x: Tensor) -> tuple[int, ...]:
    assert x.dim() >= 2
    assert x.stride(-1) == 1
    shape, strides = tuple(x.shape), x.stride()
    while len(shape) > 4:
        assert shape[0] == 1 or strides[0] == shape[1] * strides[1]
        shape = (shape[0] * shape[1], *shape[2:])
        strides = strides[1:]
    strides = (0,) * (4 - len(shape)) + strides
    shape = (1,) * (4 - len(shape)) + shape
    return (shape[1], shape[2], *strides[:3])


@triton.jit
def _norm(
    X,
    W,
    B,
    Y,
    rows,
    N: tl.constexpr,
    N1: tl.constexpr,
    N2: tl.constexpr,
    S0: tl.constexpr,
    S1: tl.constexpr,
    S2: tl.constexpr,
    EPS: tl.constexpr,
    BR: tl.constexpr,
    BC: tl.constexpr,
):
    row = tl.program_id(0) * BR + tl.arange(0, BR)
    col = tl.arange(0, BC)
    offset = _row_offset(row, N1, N2, S0, S1, S2)  # ty: ignore[invalid-argument-type]
    x = tl.load(
        X + offset[:, None] + col[None, :],
        (row[:, None] < rows) & (col[None, :] < N),
        0,
    ).to(tl.float32)
    mean = tl.sum(x, 1) / N  # ty: ignore[invalid-argument-type]
    delta = tl.where(col[None, :] < N, x - mean[:, None], 0)
    variance = tl.sum(delta * delta, 1) / N  # ty: ignore[invalid-argument-type]
    value = delta * tl.rsqrt(variance[:, None] + EPS)
    value *= tl.load(W + col, col < N, 0).to(tl.float32)[None, :]
    if B is not None:
        value += tl.load(B + col, col < N, 0).to(tl.float32)[None, :]
    tl.store(
        Y + row[:, None] * N + col[None, :],
        value,
        (row[:, None] < rows) & (col[None, :] < N),
    )


def layer_norm(
    x: Tensor,
    weight: Tensor,
    bias: Tensor | None,
    eps: float,
    dtype: torch.dtype | None = None,
) -> Tensor:
    channels = x.size(-1)
    rows = x.numel() // channels
    if dtype is None:
        dtype = (
            torch.float32
            if torch.is_autocast_enabled(x.device.type)
            else x.dtype
        )
    out = torch.empty(x.shape, device=x.device, dtype=dtype)
    _launch(
        _norm,
        (
            x,
            weight,
            bias,
            out,
            rows,
            channels,
            *layout(x),
            eps,
            4,
            1 << (channels - 1).bit_length(),
        ),
        ((rows + 3) // 4,),
        x.device,
        num_warps=4,
    )
    return out


@triton.jit
def _add_norm(
    X,
    A,
    W,
    B,
    R,
    Y,
    rows,
    N: tl.constexpr,
    N1: tl.constexpr,
    N2: tl.constexpr,
    S0: tl.constexpr,
    S1: tl.constexpr,
    S2: tl.constexpr,
    R1: tl.constexpr,
    R2: tl.constexpr,
    T0: tl.constexpr,
    T1: tl.constexpr,
    T2: tl.constexpr,
    EPS: tl.constexpr,
    BR: tl.constexpr,
    BC: tl.constexpr,
):
    row = tl.program_id(0) * BR + tl.arange(0, BR)
    col = tl.arange(0, BC)
    mask = (row[:, None] < rows) & (col[None, :] < N)
    xoffset = _row_offset(row, N1, N2, S0, S1, S2)  # ty: ignore[invalid-argument-type]
    roffset = _row_offset(row, R1, R2, T0, T1, T2)  # ty: ignore[invalid-argument-type]
    x = tl.load(X + xoffset[:, None] + col[None, :], mask, 0).to(tl.float32)
    a = tl.load(A + row[:, None] * N + col[None, :], mask, 0).to(tl.float32)
    value = (x + a).to(R.dtype.element_ty)
    tl.store(R + roffset[:, None] + col[None, :], value, mask)
    value = value.to(tl.float32)
    mean = tl.sum(value, 1) / N  # ty: ignore[invalid-argument-type]
    delta = tl.where(col[None, :] < N, value - mean[:, None], 0)
    variance = tl.sum(delta * delta, 1) / N  # ty: ignore[invalid-argument-type]
    norm = delta * tl.rsqrt(variance[:, None] + EPS)
    norm *= tl.load(W + col, col < N, 0).to(tl.float32)[None, :]
    if B is not None:
        norm += tl.load(B + col, col < N, 0).to(tl.float32)[None, :]
    tl.store(Y + row[:, None] * N + col[None, :], norm, mask)


def add_norm(
    query: Tensor,
    attention: Tensor,
    module: torch.nn.LayerNorm,
    out: Tensor | None,
) -> tuple[Tensor, Tensor]:
    query = query.expand_as(attention)
    residual = (
        torch.empty(
            attention.shape,
            device=query.device,
            dtype=torch.promote_types(query.dtype, attention.dtype),
        )
        if out is None
        else out
    )
    normalized = torch.empty(
        attention.shape, device=query.device, dtype=torch.float16
    )
    channels = query.size(-1)
    rows = query.numel() // channels
    _launch(
        _add_norm,
        (
            query,
            attention,
            module.weight,
            module.bias,
            residual,
            normalized,
            rows,
            channels,
            *layout(query),
            *layout(residual),
            module.eps,
            4,
            1 << (channels - 1).bit_length(),
        ),
        ((rows + 3) // 4,),
        query.device,
        num_warps=4,
    )
    return residual, normalized


@triton.jit
def _linear_gelu(
    X,
    W,
    B,
    Y,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    row = tl.program_id(0) * BM + tl.arange(0, BM)
    col = tl.program_id(1) * BN + tl.arange(0, BN)
    k = tl.arange(0, BK)
    total = tl.full((BM, BN), 0, tl.float32)
    for start in range(tl.cdiv(K, BK)):  # ty: ignore[invalid-argument-type]
        index = start * BK + k
        x = tl.load(
            X + row[:, None] * K + index[None, :],
            (row[:, None] < M) & (index[None, :] < K),
            0,
        )
        w = tl.load(
            W + col[None, :] * K + index[:, None],
            (col[None, :] < N) & (index[:, None] < K),
            0,
        )
        total = tl.dot(x, w.to(x.dtype), total)
    bias = tl.load(B + col, col < N, 0).to(X.dtype.element_ty).to(tl.float32)
    value = (total + bias[None, :]).to(X.dtype.element_ty).to(tl.float32)
    value = 0.5 * value * (1 + libdevice.erf(value * 0.7071067811865476))
    tl.store(
        Y + row[:, None] * N + col[None, :],
        value,
        (row[:, None] < M) & (col[None, :] < N),
    )


def linear_gelu(
    x: Tensor,
    weight: Tensor,
    bias: Tensor,
    bm: int | None = None,
    bn: int | None = None,
) -> Tensor:
    dtype = (
        torch.get_autocast_dtype(x.device.type)
        if torch.is_autocast_enabled(x.device.type)
        else weight.dtype
    )
    x = x.to(dtype)
    channels, inputs = weight.shape
    rows = x.numel() // inputs
    if bm is None or bn is None:
        if rows <= 256:
            bm, bn = 16, 64
        elif inputs >= 512:
            bm, bn = 64, 128
        elif rows <= 65_536:
            bm, bn = 64, 64
        else:
            bm, bn = 32, 128
    out = torch.empty(
        (*x.shape[:-1], channels), device=x.device, dtype=x.dtype
    )
    _launch(
        _linear_gelu,
        (x, weight, bias, out, rows, channels, inputs, bm, bn, 32),
        ((rows + bm - 1) // bm, (channels + bn - 1) // bn),
        x.device,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return out


@triton.jit
def _rope_tables(F, T, S: tl.constexpr, D: tl.constexpr, BLOCK: tl.constexpr):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    angle = (index // D).to(tl.float32) * tl.load(
        F + index % D, index < S * D, 0
    )
    tl.store(T + index, libdevice.cos(angle), index < S * D)
    tl.store(T + S * D + index, libdevice.sin(angle), index < S * D)


@triton.jit
def _rope(
    X,
    T,
    Y,
    rows,
    D: tl.constexpr,
    HEADS: tl.constexpr,
    SEQ: tl.constexpr,
    TABLE_SEQ: tl.constexpr,
    N1: tl.constexpr,
    N2: tl.constexpr,
    S0: tl.constexpr,
    S1: tl.constexpr,
    S2: tl.constexpr,
    BR: tl.constexpr,
):
    row = tl.program_id(0) * BR + tl.arange(0, BR)
    col = tl.arange(0, D)
    offset = _row_offset(row, N1, N2, S0, S1, S2)[:, None]  # ty: ignore[invalid-argument-type]
    mask = row[:, None] < rows
    x = tl.load(X + offset + col[None, :], mask, 0).to(tl.float32)
    partner = tl.load(X + offset + ((col + D // 2) % D)[None, :], mask, 0).to(
        tl.float32
    )
    t = (row // HEADS % SEQ)[:, None] * (D // 2) + (col % (D // 2))[None, :]
    cos = tl.load(T + t, mask, 0).to(X.dtype.element_ty).to(tl.float32)
    sin = (
        tl.load(T + TABLE_SEQ * D // 2 + t, mask, 0)
        .to(X.dtype.element_ty)
        .to(tl.float32)
    )
    a = (x * cos).to(X.dtype.element_ty).to(tl.float32)
    b = (partner * sin).to(X.dtype.element_ty).to(tl.float32)
    value = tl.where(col[None, :] < D // 2, a - b, a + b)
    tl.store(Y + row[:, None] * D + col[None, :], value, mask)


@triton.jit
def _qass(
    X,
    W1,
    B1,
    W2,
    B2,
    SCALE,
    Y,
    rows,
    HEADS: tl.constexpr,
    D: tl.constexpr,
    HIDDEN: tl.constexpr,
    N1: tl.constexpr,
    N2: tl.constexpr,
    S0: tl.constexpr,
    S1: tl.constexpr,
    S2: tl.constexpr,
    BR: tl.constexpr,
):
    row = tl.program_id(0) * BR + tl.arange(0, BR)
    col = tl.arange(0, D)
    hidden = tl.arange(0, HIDDEN)
    offset = _row_offset(row, N1, N2, S0, S1, S2)[:, None]  # ty: ignore[invalid-argument-type]
    x = tl.load(X + offset + col[None, :], row[:, None] < rows, 0)
    w1 = tl.load(W1 + hidden[None, :] * D + col[:, None]).to(x.dtype)
    b1 = tl.load(B1 + hidden).to(x.dtype).to(tl.float32)
    a = (tl.dot(x, w1) + b1[None, :]).to(x.dtype).to(tl.float32)
    a = (0.5 * a * (1 + libdevice.erf(a * 0.7071067811865476))).to(x.dtype)
    w2 = tl.load(W2 + col[None, :] * HIDDEN + hidden[:, None]).to(x.dtype)
    b2 = tl.load(B2 + col).to(x.dtype).to(tl.float32)
    gate = (tl.dot(a, w2) + b2[None, :]).to(x.dtype).to(tl.float32)
    gate = libdevice.tanh(gate).to(x.dtype).to(tl.float32)
    gate = (1 + gate).to(x.dtype).to(tl.float32)
    scale = tl.load(SCALE + (row % HEADS)[:, None] * D + col[None, :]).to(
        tl.float32
    )
    value = (x.to(tl.float32) * scale).to(x.dtype).to(tl.float32) * gate
    tl.store(Y + row[:, None] * D + col[None, :], value, row[:, None] < rows)


def rotary_tables(inv_freq: Tensor, seq: int) -> Tensor:
    channels = inv_freq.numel()
    table = torch.empty(
        (2, seq, channels), device=inv_freq.device, dtype=torch.float32
    )
    _launch(
        _rope_tables,
        (inv_freq, table, seq, channels, 256),
        ((seq * channels + 255) // 256,),
        inv_freq.device,
    )
    return table


def rotary(x: Tensor, table: Tensor) -> Tensor:
    seq, heads, channels = x.shape[-3:]
    out = torch.empty(x.shape, device=x.device, dtype=x.dtype)
    rows = x.numel() // channels
    _launch(
        _rope,
        (
            x,
            table,
            out,
            rows,
            channels,
            heads,
            seq,
            table.size(1),
            *layout(x),
            16,
        ),
        ((rows + 15) // 16,),
        x.device,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return out


def qass(
    query: Tensor,
    w1: Tensor,
    b1: Tensor,
    w2: Tensor,
    b2: Tensor,
    scale: Tensor,
) -> Tensor:
    channels = query.size(-1)
    out = torch.empty(query.shape, device=query.device, dtype=query.dtype)
    rows = query.numel() // channels
    _launch(
        _qass,
        (
            query,
            w1,
            b1,
            w2,
            b2,
            scale,
            out,
            rows,
            query.size(-2),
            channels,
            w1.size(0),
            *layout(query),
            32,
        ),
        ((rows + 31) // 32,),
        query.device,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return out
