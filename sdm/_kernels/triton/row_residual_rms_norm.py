# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from typing import Any, cast

import torch
import triton
import triton.language as tl
from torch import Tensor


@triton.jit
def _residual(attn, query, mlp, offset, mask):
    attn_value = tl.load(attn + offset, mask, other=0).to(tl.float32)
    query_value = tl.load(query + offset, mask, other=0).to(tl.float32)
    mlp_value = tl.load(mlp + offset, mask, other=0).to(tl.float32)
    # Match Inductor's two FP32 adds and the BF16 store before RMSNorm.
    return (
        ((attn_value + query_value) + mlp_value).to(tl.bfloat16).to(tl.float32)
    )


@triton.jit(do_not_specialize=["rows"])
def _row_residual_rms_norm_kernel(
    attn,
    query,
    mlp,
    weight,
    out,
    rows,
    tokens: tl.constexpr,
    eps: tl.constexpr,
    block_rows: tl.constexpr,
) -> None:
    row = tl.program_id(0).to(tl.int64) * block_rows + tl.arange(0, block_rows)
    column = tl.program_id(1).to(tl.int64)
    mask = row[:, None] < rows
    # Skip the four readout tokens, and write a contiguous column-major tensor.
    src = (row * tokens + column + 4)[:, None] * 256
    dst = (column * rows + row)[:, None] * 256
    group = tl.arange(0, 64)[None, :] * 4
    v0 = _residual(attn, query, mlp, src + group, mask)
    v1 = _residual(attn, query, mlp, src + group + 1, mask)
    v2 = _residual(attn, query, mlp, src + group + 2, mask)
    v3 = _residual(attn, query, mlp, src + group + 3, mask)

    # Preserve the four-element accumulation and reduction order of RMSNorm.
    total = tl.full((block_rows, 64), 0, tl.float32)
    total = tl.fma(v0, v0, total)
    total = tl.fma(v1, v1, total)
    total = tl.fma(v2, v2, total)
    total = tl.fma(v3, v3, total)
    variance = tl.sum(total, 1)
    value = tl.interleave(tl.interleave(v0, v2), tl.interleave(v1, v3))
    channel = tl.arange(0, 256)[None, :]
    value *= tl.rsqrt(variance[:, None] / 256 + eps)
    value *= tl.load(weight + channel).to(tl.float32)
    tl.store(out + dst + channel, value, mask)


def row_residual_rms_norm(
    attn: Tensor,  # [R, C + 4, 256]
    query: Tensor,
    mlp: Tensor,
    weight: Tensor,  # [256]
    eps: float,
) -> Tensor:  # [C, R, 256]
    rows, tokens, channels = query.shape
    columns = tokens - 4
    out = query.new_empty((columns, rows, channels))
    block_rows = 8
    grid = (triton.cdiv(rows, block_rows), columns)
    with torch.cuda.device(query.device):
        cast(Any, _row_residual_rms_norm_kernel)[grid](
            attn,
            query,
            mlp,
            weight,
            out,
            rows,
            tokens,
            eps,
            block_rows,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return out
