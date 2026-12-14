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

from sdm._kernels.triton.cross_attention import _cross_attention_block

_launchers: dict[tuple[Any, ...], Any] = {}


def _launch(
    kernel: Any,
    args: tuple[Any, ...],
    grid: tuple[int, ...],
    device: torch.device,
    **options: Any,
) -> None:
    current = torch.cuda.current_device()
    target = device.index if device.index is not None else current
    if current != target:
        with torch.cuda.device(target):
            _launch(
                kernel, args, grid, torch.device("cuda", target), **options
            )
        return
    signature = tuple(
        (arg.dtype, arg.data_ptr() % 16) if isinstance(arg, Tensor) else arg
        for arg in args
    )
    key = (kernel, target, grid, signature, tuple(options.items()))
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
    SW1,
    SB1,
    SW2,
    SB2,
    LOGKEY,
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
    if SW1 is not None:
        row = row * HEADS + tl.program_id(1)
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
    if SW1 is None:
        scale = tl.load(SCALE + (row % HEADS)[:, None] * D + col[None, :]).to(
            tl.float32
        )
    else:
        sw1 = tl.load(SW1 + hidden).to(tl.float16).to(tl.float32)
        sb1 = tl.load(SB1 + hidden).to(tl.float16).to(tl.float32)
        base = (
            (LOGKEY.to(tl.float16).to(tl.float32) * sw1 + sb1)
            .to(tl.float16)
            .to(tl.float32)
        )
        base = (
            (0.5 * base * (1 + libdevice.erf(base * 0.7071067811865476)))
            .to(tl.float16)
            .to(tl.float32)
        )
        index = tl.program_id(1) * D + col
        sw2 = (
            tl.load(SW2 + index[None, :] * HIDDEN + hidden[:, None])
            .to(tl.float16)
            .to(tl.float32)
        )
        sb2 = tl.load(SB2 + index).to(tl.float16).to(tl.float32)
        scale = (
            (tl.sum(base[:, None] * sw2, 0) + sb2)  # ty: ignore[invalid-argument-type]
            .to(tl.float16)
            .to(tl.float32)[None, :]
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
    scale: Tensor | None,
    scale_weights: tuple[Tensor, Tensor, Tensor, Tensor] | None = None,
    log_key_len: float = 0.0,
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
            *(scale_weights if scale_weights is not None else (None,) * 4),
            log_key_len,
            rows,
            query.size(-2),
            channels,
            w1.size(0),
            *layout(query),
            32,
        ),
        ((rows + 31) // 32,)
        if scale_weights is None
        else (triton.cdiv(rows // query.size(-2), 32), query.size(-2)),  # ty: ignore[invalid-argument-type]
        query.device,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return out


@triton.jit
def _short_attention(
    Q,
    K,
    V,
    Y,
    QS: tl.constexpr,
    KS: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    Q0: tl.constexpr,
    Q1: tl.constexpr,
    Q2: tl.constexpr,
    K0: tl.constexpr,
    K1: tl.constexpr,
    K2: tl.constexpr,
    V0: tl.constexpr,
    V1: tl.constexpr,
    V2: tl.constexpr,
    SCALE: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    tiles = tl.cdiv(QS, BM)  # ty: ignore[invalid-argument-type]
    row = ((tl.program_id(0) % tiles) * BM + tl.arange(0, BM)).to(tl.int64)
    bh = tl.program_id(0) // tiles
    batch, head = (bh // H).to(tl.int64), bh % H
    key = tl.arange(0, BN)
    channel = tl.arange(0, D)
    q = tl.load(
        Q + batch * Q0 + head * Q2 + row[:, None] * Q1 + channel[None, :],
        row[:, None] < QS,
        0,
    )
    k = tl.load(
        K + batch * K0 + head * K2 + key[None, :] * K1 + channel[:, None],
        key[None, :] < KS,
        0,
    )
    score = tl.dot(q, k) * (SCALE * 1.4426950408889634)
    score = tl.where(key[None, :] < KS, score, -float("inf"))
    maximum = tl.max(score, 1)  # ty: ignore[invalid-argument-type]
    p = tl.exp2(score - maximum[:, None])
    denom = tl.sum(p, 1)  # ty: ignore[invalid-argument-type]
    v = tl.load(
        V + batch * V0 + head * V2 + key[:, None] * V1 + channel[None, :],
        key[:, None] < KS,
        0,
    )
    result = tl.dot(p.to(tl.float16), v) / denom[:, None]
    tl.store(
        Y + ((batch * QS + row[:, None]) * H + head) * D + channel[None, :],
        result,
        row[:, None] < QS,
    )


def short_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    bm: int = 32,
    warps: int = 4,
    scale: float | None = None,
) -> Tensor:
    batch, qs, heads, d = q.shape
    ks = k.size(1)
    out = torch.empty_like(q, memory_format=torch.contiguous_format)
    _launch(
        _short_attention,
        (
            q,
            k,
            v,
            out,
            qs,
            ks,
            heads,
            d,
            *q.stride()[:3],
            *k.stride()[:3],
            *v.stride()[:3],
            (d**-0.5 if scale is None else scale),
            bm,
            triton.next_power_of_2(ks),  # ty: ignore[invalid-argument-type]
        ),
        (triton.cdiv(qs, bm) * batch * heads,),  # ty: ignore[invalid-argument-type]
        q.device,
        num_warps=warps,
        num_stages=1,
    )
    return out


@triton.jit
def _scalar_mlp(X, W1, B1, W2, B2, Y, N: tl.constexpr, BLOCK: tl.constexpr):
    hidden = tl.arange(0, 64)
    col = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    value = tl.load(X).to(tl.float16).to(tl.float32)
    a = tl.load(W1 + hidden).to(tl.float16).to(tl.float32)
    b = tl.load(B1 + hidden).to(tl.float16).to(tl.float32)
    h = (value * a + b).to(tl.float16).to(tl.float32)
    h = (
        (0.5 * h * (1 + libdevice.erf(h * 0.7071067811865476)))
        .to(tl.float16)
        .to(tl.float32)
    )
    w = (
        tl.load(W2 + col[:, None] * 64 + hidden[None, :], col[:, None] < N, 0)
        .to(tl.float16)
        .to(tl.float32)
    )
    result = tl.sum(w * h[None, :], 1)  # ty: ignore[invalid-argument-type]
    result += tl.load(B2 + col, col < N, 0).to(tl.float16).to(tl.float32)
    tl.store(Y + col, result, col < N)


def scalar_mlp(
    x: Tensor, w1: Tensor, b1: Tensor, w2: Tensor, b2: Tensor
) -> Tensor:
    n = w2.size(0)
    out = torch.empty((*x.shape[:-1], n), device=x.device, dtype=torch.float16)
    _launch(
        _scalar_mlp,
        (x, w1, b1, w2, b2, out, n, 32),
        (triton.cdiv(n, 32),),  # ty: ignore[invalid-argument-type]
        x.device,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return out


@triton.jit
def _project_add_norm(
    A,
    X,
    W,
    B,
    NW,
    NB,
    R,
    Y,
    M,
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
    BM: tl.constexpr,
    BK: tl.constexpr,
):
    row = tl.program_id(0) * BM + tl.arange(0, BM)
    col = tl.arange(0, N)
    kk = tl.arange(0, BK)
    acc = tl.full((BM, N), 0, tl.float32)
    for i in range(tl.cdiv(N, BK)):  # ty: ignore[invalid-argument-type]
        k = i * BK + kk
        a = tl.load(A + row[:, None] * N + k[None, :], row[:, None] < M, 0)
        w = tl.load(W + col[None, :] * N + k[:, None]).to(tl.float16)
        acc = tl.dot(a, w, acc)
    if B is not None:
        acc += tl.load(B + col).to(tl.float16).to(tl.float32)[None, :]
    attn = acc.to(tl.float16).to(tl.float32)
    xoffset = _row_offset(row, N1, N2, S0, S1, S2)  # ty: ignore[invalid-argument-type]
    x = tl.load(X + xoffset[:, None] + col[None, :], row[:, None] < M, 0).to(
        tl.float32
    )
    value = (x + attn).to(R.dtype.element_ty).to(tl.float32)
    roffset = _row_offset(row, R1, R2, T0, T1, T2)  # ty: ignore[invalid-argument-type]
    tl.store(R + roffset[:, None] + col[None, :], value, row[:, None] < M)
    delta = value - tl.sum(value, 1)[:, None] / N  # ty: ignore[invalid-argument-type]
    norm = delta * tl.rsqrt(tl.sum(delta * delta, 1) / N + EPS)[:, None]  # ty: ignore[invalid-argument-type]
    norm *= tl.load(NW + col).to(tl.float32)[None, :]
    if NB is not None:
        norm += tl.load(NB + col).to(tl.float32)[None, :]
    tl.store(Y + row[:, None] * N + col[None, :], norm, row[:, None] < M)


def project_add_norm(
    a: Tensor,
    x: Tensor,
    w: Tensor,
    b: Tensor | None,
    nw: Tensor,
    nb: Tensor | None,
    eps: float,
    out: Tensor | None = None,
    bm: int | None = None,
    bk: int | None = None,
) -> tuple[Tensor, Tensor]:
    x = x.expand_as(a)
    n = a.size(-1)
    m = a.numel() // n
    residual = (
        torch.empty(a.shape, device=x.device, dtype=x.dtype)
        if out is None
        else out
    )
    normalized = torch.empty(a.shape, device=x.device, dtype=torch.float16)
    if bm is None:
        bm = 16 if n == 512 or m <= 256 else 64 if m <= 65536 else 32
    if bk is None:
        bk = 32 if n == 512 or 256 < m <= 65536 else 64
    _launch(
        _project_add_norm,
        (
            a,
            x,
            w,
            b,
            nw,
            nb,
            residual,
            normalized,
            m,
            n,
            *layout(x),
            *layout(residual),
            eps,
            bm,
            bk,
        ),
        (triton.cdiv(m, bm),),  # ty: ignore[invalid-argument-type]
        x.device,
        num_warps=4,
        num_stages=1,
        enable_fp_fusion=False,
    )
    return residual, normalized


@triton.jit
def _linear_add(
    X,
    W,
    B,
    R,
    Y,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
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
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    row = tl.program_id(0) * BM + tl.arange(0, BM)
    col = tl.program_id(1) * BN + tl.arange(0, BN)
    kk = tl.arange(0, BK)
    acc = tl.full((BM, BN), 0, tl.float32)
    for i in range(tl.cdiv(K, BK)):  # ty: ignore[invalid-argument-type]
        k = i * BK + kk
        x = tl.load(
            X + row[:, None] * K + k[None, :],
            (row[:, None] < M) & (k[None, :] < K),
            0,
        )
        w = tl.load(
            W + col[None, :] * K + k[:, None],
            (col[None, :] < N) & (k[:, None] < K),
            0,
        ).to(tl.float16)
        acc = tl.dot(x, w, acc)
    if B is not None:
        acc += (
            tl.load(B + col, col < N, 0).to(tl.float16).to(tl.float32)[None, :]
        )
    value = acc.to(tl.float16).to(tl.float32)
    offset = _row_offset(row, N1, N2, S0, S1, S2)  # ty: ignore[invalid-argument-type]
    value += tl.load(
        R + offset[:, None] + col[None, :],
        (row[:, None] < M) & (col[None, :] < N),
        0,
    ).to(tl.float32)
    yoffset = _row_offset(row, R1, R2, T0, T1, T2)  # ty: ignore[invalid-argument-type]
    tl.store(
        Y + yoffset[:, None] + col[None, :],
        value,
        (row[:, None] < M) & (col[None, :] < N),
    )


def linear_add(
    x: Tensor,
    w: Tensor,
    b: Tensor | None,
    residual: Tensor,
    out: Tensor | None = None,
    bm: int | None = None,
    bn: int | None = None,
    bk: int | None = None,
) -> Tensor:
    n, k = w.shape
    m = x.numel() // k
    if n == 512 and m <= 512:
        if bm is None:
            bm = 16 if m <= 32 else 32
        if bk is None:
            bk = 128 if m <= 32 else 64 if m <= 128 else 32
        if bn is None:
            bn = 64
    if bm is None:
        bm = 16 if n == 512 or m <= 256 else 64 if m <= 65536 else 32
    if bk is None:
        bk = 32 if n == 512 or 256 < m <= 65536 else 64
    if bn is None:
        bn = 128
    if out is None:
        out = torch.empty(
            residual.shape, device=x.device, dtype=residual.dtype
        )
    _launch(
        _linear_add,
        (
            x,
            w,
            b,
            residual,
            out,
            m,
            n,
            k,
            *layout(residual),
            *layout(out),
            bm,
            bn,
            bk,
        ),
        (triton.cdiv(m, bm), triton.cdiv(n, bn)),  # ty: ignore[invalid-argument-type]
        x.device,
        num_warps=4,
        num_stages=2,
        enable_fp_fusion=False,
    )
    return out


@triton.jit
def _norm_qkv_rope(
    X,
    NW,
    NB,
    W,
    B,
    T,
    Y,
    M,
    S: tl.constexpr,
    TS: tl.constexpr,
    N1: tl.constexpr,
    N2: tl.constexpr,
    S0: tl.constexpr,
    S1: tl.constexpr,
    S2: tl.constexpr,
    EPS: tl.constexpr,
    BM: tl.constexpr,
):
    row = tl.program_id(0) * BM + tl.arange(0, BM)
    block = tl.program_id(1)
    col = tl.arange(0, 128)
    k = tl.arange(0, 128)
    offset = _row_offset(row, N1, N2, S0, S1, S2)  # ty: ignore[invalid-argument-type]
    x = tl.load(X + offset[:, None] + k[None, :], row[:, None] < M, 0).to(
        tl.float32
    )
    delta = x - tl.sum(x, 1)[:, None] / 128  # ty: ignore[invalid-argument-type]
    norm = delta * tl.rsqrt(tl.sum(delta * delta, 1) / 128 + EPS)[:, None]  # ty: ignore[invalid-argument-type]
    norm *= tl.load(NW + k).to(tl.float32)[None, :]
    if NB is not None:
        norm += tl.load(NB + k).to(tl.float32)[None, :]
    w = tl.load(W + (block * 128 + col[None, :]) * 128 + k[:, None]).to(
        tl.float16
    )
    acc = tl.dot(norm.to(tl.float16), w)
    if B is not None:
        acc += (
            tl.load(B + block * 128 + col)
            .to(tl.float16)
            .to(tl.float32)[None, :]
        )
    value = acc.to(tl.float16)
    if block < 2:
        partner = (col // 16) * 16 + (col % 16 + 8) % 16
        other = tl.gather(
            value, tl.broadcast_to(partner[None, :], (BM, 128)), 1
        )
        position = row % S
        cos = (
            tl.load(T + position[:, None] * 8 + (col[None, :] % 8))
            .to(tl.float16)
            .to(tl.float32)
        )
        sin = (
            tl.load(T + TS * 8 + position[:, None] * 8 + (col[None, :] % 8))
            .to(tl.float16)
            .to(tl.float32)
        )
        a = (value.to(tl.float32) * cos).to(tl.float16).to(tl.float32)
        b = (other.to(tl.float32) * sin).to(tl.float16).to(tl.float32)
        value = tl.where(col[None, :] % 16 < 8, a - b, a + b).to(tl.float16)
    tl.store(
        Y + row[:, None] * 384 + block * 128 + col[None, :],
        value,
        row[:, None] < M,
    )


def norm_qkv_rope(
    x: Tensor,
    nw: Tensor,
    nb: Tensor | None,
    w: Tensor,
    b: Tensor | None,
    table: Tensor,
    eps: float,
    bm: int = 64,
) -> Tensor:
    m = x.numel() // 128
    s = x.size(-2)
    out = torch.empty(
        (*x.shape[:-1], 384), device=x.device, dtype=torch.float16
    )
    _launch(
        _norm_qkv_rope,
        (
            x,
            nw,
            nb,
            w,
            b,
            table,
            out,
            m,
            s,
            table.size(1),
            *layout(x),
            eps,
            bm,
        ),
        (triton.cdiv(m, bm), 3),  # ty: ignore[invalid-argument-type]
        x.device,
        num_warps=4,
        num_stages=1,
        enable_fp_fusion=False,
    )
    return out


def cross_attention_block(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    norm_weight: Tensor,
    norm_bias: Tensor | None,
    qkv_weight: Tensor,
    qkv_bias: Tensor | None,
    projection_weight: Tensor,
    projection_bias: Tensor | None,
    mlp_norm_weight: Tensor,
    mlp_norm_bias: Tensor | None,
    first_weight: Tensor,
    first_bias: Tensor | None,
    last_weight: Tensor,
    last_bias: Tensor | None,
    eps: float,
    mlp_eps: float,
    out: Tensor | None = None,
) -> Tensor:
    rows = query.size(-2)
    batches = query.numel() // (rows * 128)
    key = key.reshape(-1, 128, 128)
    value = value.reshape(-1, 128, 128)
    if out is None:
        out = torch.empty_like(query)
    _launch(
        kernel=_cross_attention_block,
        args=(
            query,
            key,
            value,
            norm_weight,
            norm_bias,
            qkv_weight,
            qkv_bias,
            projection_weight,
            projection_bias,
            mlp_norm_weight,
            mlp_norm_bias,
            first_weight,
            first_bias,
            last_weight,
            last_bias,
            out,
            rows,
            key.stride(0),
            key.stride(1),
            eps,
            mlp_eps,
            64,
        ),
        grid=(batches * triton.cdiv(rows, 64),),  # ty: ignore[invalid-argument-type]
        device=query.device,
        num_warps=8,
        num_stages=1,
        enable_fp_fusion=False,
    )
    return out
