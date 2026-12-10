# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from typing import Any, cast

import torch
import triton
import triton.language as tl
from torch import Tensor


@triton.jit(do_not_specialize=["rows"])
def _widen_per_head(
    codes,
    scales,
    output,
    rows,
    batch_stride,
    row_stride,
    head_stride,
    channel_stride,
    scale_batch_stride,
    scale_head_stride,
    heads: tl.constexpr,
    block: tl.constexpr,
) -> None:
    batch = tl.program_id(1).to(tl.int64)
    index = tl.program_id(0) * block + tl.arange(0, block)
    row = index // (heads * 64)
    head = index // 64 % heads
    channel = index % 64
    offset = (
        batch * batch_stride
        + row.to(tl.int64) * row_stride
        + head.to(tl.int64) * head_stride
        + channel.to(tl.int64) * channel_stride
    )
    raw = tl.load(codes + offset, row < rows, other=0)
    value = raw.to(tl.float8e4nv, bitcast=True).to(tl.float32)
    scale_offset = (
        batch * scale_batch_stride + head.to(tl.int64) * scale_head_stride
    )
    scale = tl.load(scales + scale_offset)
    output_offset = batch * rows * heads * 64 + index
    tl.store(output + output_offset, value * scale, row < rows)


def dequantize_per_head(
    codes: Tensor, scales: Tensor, dtype: torch.dtype
) -> Tensor:
    """Materialize per-head FP8 cache values in their attention dtype."""
    batch, rows, heads, channels = codes.shape
    output = torch.empty(codes.shape, device=codes.device, dtype=dtype)
    block = 2048
    grid = ((rows * heads * channels + block - 1) // block, batch)
    with torch.cuda.device(codes.device):
        cast(Any, _widen_per_head)[grid](
            codes.view(torch.uint8),
            scales,
            output,
            rows,
            *codes.stride(),
            scales.stride(0),
            scales.stride(2),
            heads,
            block,
        )
    return output
