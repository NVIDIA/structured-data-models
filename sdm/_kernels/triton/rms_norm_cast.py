# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from typing import Any, cast

import torch
import triton
import triton.language as tl
from torch import Tensor

# Rows of the input are addressed through up to this many batch dimensions,
# so that strided inputs and broadcast tables need no copy:
_MAX_DIMS = 4


@triton.jit
def _offsets(row, n1, n2, n3, s0, s1, s2, s3) -> tl.tensor:  # ty: ignore[invalid-argument-type]
    i3 = row % n3
    rest = row // n3
    i2 = rest % n2
    rest = rest // n2
    i1 = rest % n1
    i0 = rest // n1
    return i0 * s0 + i1 * s1 + i2 * s2 + i3 * s3


@triton.jit
def _load_input(
    x_ptr,
    cos_ptr,
    sin_ptr,
    row,
    x_offsets,
    c,
    mask,
    channels: tl.constexpr,
    seq_len,
    num_heads,
) -> tl.tensor:
    offsets = x_offsets[:, None]
    value = tl.load(x_ptr + offsets + c, mask=mask, other=0).to(tl.float32)
    if cos_ptr is not None:
        first = c < channels // 2
        partner = tl.where(first, c + channels // 2, c - channels // 2)
        other = tl.load(x_ptr + offsets + partner, mask=mask, other=0).to(
            tl.float32
        )
        table = (row // num_heads % seq_len)[:, None] * (channels // 2)
        table += c % (channels // 2)
        cos = tl.load(cos_ptr + table, mask=mask, other=0).to(tl.float32)
        sin = tl.load(sin_ptr + table, mask=mask, other=0).to(tl.float32)
        # Eager RoPE rounds both products and their sum in the input dtype.
        dtype = x_ptr.dtype.element_ty
        a = (value * cos).to(dtype).to(tl.float32)
        b = (other * sin).to(dtype).to(tl.float32)
        value = tl.where(first, a - b, a + b).to(dtype).to(tl.float32)
    return value


@triton.jit(
    do_not_specialize=[
        "rows",
        "seq_len",
        "num_heads",
        "n1",
        "n2",
        "n3",
        "xs0",
        "xs1",
        "xs2",
        "xs3",
        "ts0",
        "ts1",
        "ts2",
        "ts3",
        "fs0",
        "fs1",
        "fs2",
        "fs3",
    ]
)
def _rms_norm_cast_kernel(
    x_ptr,
    weight_ptr,
    cos_ptr,
    sin_ptr,
    rot_cos_ptr,
    rot_sin_ptr,
    factor_ptr,
    out_ptr,
    rows,
    seq_len,
    num_heads,
    n1,
    n2,
    n3,
    xs0,
    xs1,
    xs2,
    xs3,
    ts0,
    ts1,
    ts2,
    ts3,
    fs0,
    fs1,
    fs2,
    fs3,
    channels: tl.constexpr,
    rotation_width: tl.constexpr,
    eps: tl.constexpr,
    block_rows: tl.constexpr,
) -> None:
    row = tl.program_id(0).to(tl.int64) * block_rows + tl.arange(0, block_rows)
    mask = row[:, None] < rows
    x_offsets = _offsets(row, n1, n2, n3, xs0, xs1, xs2, xs3)  # ty: ignore[invalid-argument-type]
    groups = tl.arange(0, channels // 4)[None, :]
    total = tl.full((block_rows, channels // 4), 0, tl.float32)
    for i in tl.static_range(4):
        v = _load_input(  # ty: ignore[invalid-argument-type]
            x_ptr,
            cos_ptr,
            sin_ptr,
            row,
            x_offsets,
            groups * 4 + i,
            mask,
            channels,
            seq_len,
            num_heads,
        )
        total = tl.fma(v, v, total)
    if channels == 32:
        # Preserve CUDA's shuffle order when Triton packs adjacent groups.
        for shift in tl.static_range(2, -1, -1):
            indices = tl.broadcast_to(groups ^ (1 << shift), (block_rows, 8))
            total += tl.gather(total, indices, axis=1)
        total = tl.where(groups == 0, total, 0)
    variance = tl.sum(total, 1)  # ty: ignore[invalid-argument-type]
    inv_rms = tl.rsqrt(variance[:, None] / channels + eps)
    c = tl.arange(0, channels)[None, :]
    value = _load_input(  # ty: ignore[invalid-argument-type]
        x_ptr,
        cos_ptr,
        sin_ptr,
        row,
        x_offsets,
        c,
        mask,
        channels,
        seq_len,
        num_heads,
    )
    value *= inv_rms
    if weight_ptr is not None:
        value *= tl.load(weight_ptr + c).to(tl.float32)
    if rot_cos_ptr is not None:
        # Rotate the normalized channel pairs (i, i + rotation_width):
        rotated = c < 2 * rotation_width
        first = c < rotation_width
        partner = tl.where(
            first, c + rotation_width, tl.where(rotated, c - rotation_width, c)
        )
        other = _load_input(  # ty: ignore[invalid-argument-type]
            x_ptr,
            cos_ptr,
            sin_ptr,
            row,
            x_offsets,
            partner,
            mask,
            channels,
            seq_len,
            num_heads,
        )
        other *= inv_rms
        if weight_ptr is not None:
            other *= tl.load(weight_ptr + partner).to(tl.float32)
        pair = tl.where(rotated, c % rotation_width, 0)
        table = _offsets(row, n1, n2, n3, ts0, ts1, ts2, ts3)[:, None] + pair  # ty: ignore[invalid-argument-type]
        live = mask & rotated
        cos = tl.load(rot_cos_ptr + table, mask=live, other=1).to(tl.float32)
        sin = tl.load(rot_sin_ptr + table, mask=live, other=0).to(tl.float32)
        value = tl.where(
            first, value * cos - other * sin, value * cos + other * sin
        )
    if factor_ptr is not None:
        f_offsets = _offsets(row, n1, n2, n3, fs0, fs1, fs2, fs3)  # ty: ignore[invalid-argument-type]
        value *= tl.load(factor_ptr + f_offsets, mask=row < rows, other=0).to(
            tl.float32
        )[:, None]
    tl.store(out_ptr + row[:, None] * channels + c, value, mask=mask)


def _layout(
    shape: list[int],
    strides: list[list[int]],
) -> tuple[list[int], list[list[int]]] | None:
    # Drop unit dimensions and merge dimensions that are contiguous in every
    # tensor, so that most layouts fit into `_MAX_DIMS` batch dimensions:
    sizes: list[int] = []
    merged: list[list[int]] = [[] for _ in strides]
    for dim, size in enumerate(shape):
        if size == 1:
            continue
        if sizes and all(
            m[-1] == s[dim] * size
            for m, s in zip(merged, strides, strict=True)
        ):
            sizes[-1] *= size
            for m, s in zip(merged, strides, strict=True):
                m[-1] = s[dim]
            continue
        sizes.append(size)
        for m, s in zip(merged, strides, strict=True):
            m.append(s[dim])
    if len(sizes) > _MAX_DIMS:
        return None
    pad = _MAX_DIMS - len(sizes)
    return [1] * pad + sizes, [[0] * pad + m for m in merged]


def rms_norm_cast(
    x: Tensor,
    weight: Tensor | None,
    eps: float,
    rope: tuple[Tensor, Tensor] | None,
    dtype: torch.dtype,
    rotation: tuple[Tensor, Tensor] | None = None,
    factor: Tensor | None = None,
) -> Tensor:
    if x.stride(-1) != 1:
        x = x.contiguous()
    if weight is not None:
        weight = weight.contiguous()
    cos, sin = (
        (None, None)
        if rope is None
        else (table.contiguous() for table in rope)
    )
    channels = x.size(-1)
    shape = list(x.shape[:-1])
    rot_cos = rot_sin = None
    rotation_width = 0
    if rotation is not None:
        rotation_width = rotation[0].size(-1)
        rot_cos, rot_sin = (
            table.expand(*shape, rotation_width) for table in rotation
        )
        if rot_cos.stride() != rot_sin.stride() or rot_cos.stride(-1) != 1:
            rot_cos, rot_sin = rot_cos.contiguous(), rot_sin.contiguous()
    if factor is not None:
        factor = factor.expand(*shape, 1)

    def strides() -> list[list[int]]:
        out = [list(x.stride()[:-1])]
        out.append(
            list(rot_cos.stride()[:-1])
            if rot_cos is not None
            else [0] * len(shape)
        )
        out.append(
            list(factor.stride()[:-1])
            if factor is not None
            else [0] * len(shape)
        )
        return out

    layout = _layout(shape, strides())
    if layout is None:
        x = x.contiguous()
        if rot_cos is not None and rot_sin is not None:
            rot_cos, rot_sin = rot_cos.contiguous(), rot_sin.contiguous()
        if factor is not None:
            factor = factor.contiguous()
        layout = _layout(shape, strides())
    assert layout is not None
    sizes, (xs, ts, fs) = layout

    rows = x.numel() // channels
    block_rows = 8
    grid = ((rows + block_rows - 1) // block_rows,)
    out = torch.empty(x.shape, device=x.device, dtype=dtype)
    with torch.cuda.device(x.device):
        cast(Any, _rms_norm_cast_kernel)[grid](
            x,
            weight,
            cos,
            sin,
            rot_cos,
            rot_sin,
            factor,
            out,
            rows,
            x.size(-3) if rope is not None else 1,
            x.size(-2) if rope is not None else 1,
            sizes[1],
            sizes[2],
            sizes[3],
            *xs,
            *ts,
            *fs,
            channels,
            rotation_width,
            eps,
            block_rows,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return out
