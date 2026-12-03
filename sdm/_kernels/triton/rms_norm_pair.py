# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from typing import Any, cast

import torch
import triton
import triton.language as tl
from torch import Tensor


@triton.jit(do_not_specialize=["rows"])
def _rms_norm_pair_kernel(
    x_ptr,
    query_weight,
    kv_weight,
    query_out,
    kv_out,
    rows,
    query_tokens: tl.constexpr,
    kv_tokens: tl.constexpr,
    eps: tl.constexpr,
    block_rows: tl.constexpr,
) -> None:
    row = tl.program_id(0).to(tl.int64) * block_rows + tl.arange(0, block_rows)
    offsets = row[:, None] * 256
    valid = row[:, None] < rows
    groups = tl.arange(0, 64)[None, :]
    total = tl.full((block_rows, 64), 0, tl.float32)
    # Keep the group-of-four accumulation order of RMSNorm.
    for i in tl.static_range(4):
        value = tl.load(x_ptr + offsets + 4 * groups + i, valid, 0).to(
            tl.float32
        )
        total = tl.fma(value, value, total)
    variance = tl.sum(total, 1)  # ty: ignore[invalid-argument-type]
    channel = tl.arange(0, 256)[None, :]
    value = tl.load(x_ptr + offsets + channel, valid, 0).to(tl.float32)
    normalized = value * tl.rsqrt(variance[:, None] / 256 + eps)

    kv_scale = tl.load(kv_weight + channel).to(tl.float32)
    tl.store(kv_out + offsets + channel, normalized * kv_scale, valid)

    query_scale = tl.load(query_weight + channel).to(tl.float32)
    if query_tokens == kv_tokens:
        query_offsets = offsets
        query_valid = valid
    else:
        token = row[:, None] % kv_tokens
        query_offsets = (
            row[:, None] // kv_tokens * query_tokens + token
        ) * 256
        query_valid = valid & (token < query_tokens)
    tl.store(
        query_out + query_offsets + channel,
        normalized * query_scale,
        query_valid,
    )


def rms_norm_pair(
    x: Tensor,
    query_weight: Tensor,
    kv_weight: Tensor,
    query_tokens: int,
    eps: float,
) -> tuple[Tensor, Tensor]:
    """Normalize a contiguous BF16 row buffer and its query token prefix."""
    kv_tokens = x.size(-2)
    query = x.new_empty((*x.shape[:-2], query_tokens, 256))
    key_value = torch.empty_like(x)
    rows = x.numel() // 256
    block_rows = 8
    grid = ((rows + block_rows - 1) // block_rows,)
    with torch.cuda.device(x.device):
        cast(Any, _rms_norm_pair_kernel)[grid](
            x,
            query_weight.contiguous(),
            kv_weight.contiguous(),
            query,
            key_value,
            rows,
            query_tokens,
            kv_tokens,
            eps,
            block_rows,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return query, key_value
