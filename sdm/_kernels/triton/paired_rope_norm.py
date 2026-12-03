# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fuse KumoTabular's compiled FP32 rotation and head RMSNorm on BF16 Q/K."""

import torch
import triton
import triton.language as tl
from torch import Tensor
from triton.language.extra.cuda import libdevice


@triton.jit(do_not_specialize=["tokens"])
def _rotary_tables(inv_freq, cosine, sine, tokens, BLOCK: tl.constexpr):
    offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    theta = (offset // 32).to(tl.float32) * tl.load(inv_freq + offset % 32)
    valid = offset < tokens * 32
    tl.store(cosine + offset, libdevice.cos(theta), valid)
    tl.store(sine + offset, libdevice.sin(theta), valid)


@triton.jit
def _sum_four(values, ROWS: tl.constexpr):
    even, odd = tl.split(values.reshape(ROWS, 8, 2, 2))
    v0, v2 = tl.split(even)
    v1, v3 = tl.split(odd)
    accum = tl.fma(v1, v1, v0 * v0)
    accum = tl.fma(v2, v2, accum)
    return tl.fma(v3, v3, accum)


@triton.jit
def _rotate_and_normalize(
    x,
    out,
    cosine,
    sine,
    row,
    rows,
    tokens,
    token_stride,
    ROWS: tl.constexpr,
    EPS: tl.constexpr,
):
    lane = tl.arange(0, 32)[None, :]
    token = row[:, None] // 4
    idx = token * token_stride + (row[:, None] % 4) * 64 + lane
    valid = row[:, None] < rows
    table_idx = (token % tokens) * 32 + lane
    cos = tl.load(cosine + table_idx, valid, 0)
    sin = tl.load(sine + table_idx, valid, 0)
    low = tl.load(x + idx, valid, 0).to(tl.float32)
    high = tl.load(x + idx + 32, valid, 0).to(tl.float32)

    # Match the compiled rotation's FP32 multiply/FMA and BF16 store.
    rot_low = tl.fma(low, cos, -(high * sin)).to(tl.bfloat16).to(tl.float32)
    rot_high = tl.fma(high, cos, low * sin).to(tl.bfloat16).to(tl.float32)
    # The packed layout can otherwise reduce adjoining groups first.
    # Main performs XOR pairing in order 8, 4, 2, 1.
    groups = tl.arange(0, 8)[None, :]
    partial = _sum_four(rot_low, ROWS) + _sum_four(rot_high, ROWS)
    for shift in tl.static_range(2, -1, -1):
        paired = tl.broadcast_to(groups ^ (1 << shift), (ROWS, 8))
        partial += tl.gather(partial, paired, axis=1)
    sum_squares = tl.sum(tl.where(groups == 0, partial, 0), axis=1)
    scale = tl.rsqrt(sum_squares[:, None] * (1.0 / 64) + EPS)
    rot_low *= scale
    rot_high *= scale

    out_idx = row[:, None] * 64 + lane
    tl.store(out + out_idx, rot_low, valid)
    tl.store(out + out_idx + 32, rot_high, valid)


@triton.jit(
    do_not_specialize=["q_rows", "k_rows", "q_tokens", "k_tokens", "q_blocks"]
)
def _paired_rope_norm(
    query,
    key,
    out_query,
    out_key,
    cosine,
    sine,
    q_rows,
    k_rows,
    q_tokens,
    k_tokens,
    q_blocks,
    Q_STRIDE: tl.constexpr,
    K_STRIDE: tl.constexpr,
    ROWS: tl.constexpr,
    EPS: tl.constexpr,
):
    block = tl.program_id(0)
    rows = tl.arange(0, ROWS)
    if block < q_blocks:
        _rotate_and_normalize(
            query,
            out_query,
            cosine,
            sine,
            block * ROWS + rows,
            q_rows,
            q_tokens,
            Q_STRIDE,
            ROWS,
            EPS,
        )
    else:
        _rotate_and_normalize(
            key,
            out_key,
            cosine,
            sine,
            (block - q_blocks) * ROWS + rows,
            k_rows,
            k_tokens,
            K_STRIDE,
            ROWS,
            EPS,
        )


def rotary_pair(
    query: Tensor,
    key: Tensor,
    inv_freq: Tensor,
    eps: float = 1e-6,
) -> tuple[Tensor, Tensor]:
    """Rotate and normalize four packed 64-channel BF16 heads."""
    query_tokens, key_tokens = query.size(1), key.size(1)
    cosine = inv_freq.new_empty((key_tokens, 32))
    sine = torch.empty_like(cosine)
    query_out = torch.empty_like(query, memory_format=torch.contiguous_format)
    key_out = torch.empty_like(key, memory_format=torch.contiguous_format)
    query_rows = query.size(0) * query_tokens * 4
    key_rows = key.size(0) * key_tokens * 4
    rows_per_block = 8
    q_blocks = triton.cdiv(query_rows, rows_per_block)
    k_blocks = triton.cdiv(key_rows, rows_per_block)

    with torch.cuda.device(query.device):
        _rotary_tables[(triton.cdiv(key_tokens * 32, 128),)](
            inv_freq,
            cosine,
            sine,
            key_tokens,
            BLOCK=128,
            num_warps=4,
            enable_fp_fusion=True,
        )
        _paired_rope_norm[(q_blocks + k_blocks,)](
            query,
            key,
            query_out,
            key_out,
            cosine,
            sine,
            query_rows,
            key_rows,
            query_tokens,
            key_tokens,
            q_blocks,
            Q_STRIDE=query.stride(1),
            K_STRIDE=key.stride(1),
            ROWS=rows_per_block,
            EPS=eps,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return query_out, key_out
