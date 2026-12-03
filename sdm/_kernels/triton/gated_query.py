# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import math
from typing import Any, cast

import torch
import triton
import triton.language as tl
from torch import Tensor
from triton.language.extra.cuda import libdevice


@triton.jit
def _bias_epilogue(accumulator, bias) -> tl.tensor:
    # Keep bias after the MMA accumulation. Folding it into the initial
    # accumulator can change the BF16 result of the linear layer.
    return tl.inline_asm_elementwise(
        "add.rn.f32 $0, $1, $2;",
        constraints="=f,f,f",
        args=[accumulator, bias],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit(do_not_specialize=["rows"])
def _gated_query_kernel(
    query,
    up_weight,
    up_bias,
    down_weight,
    down_bias,
    head_scale,
    output,
    rows,
    block_rows: tl.constexpr,
    log_length: tl.constexpr,
) -> None:
    row = tl.program_id(0).to(tl.int64) * block_rows + tl.arange(0, block_rows)
    channel = tl.arange(0, 64)
    offset = row[:, None] * 64 + channel[None, :]
    valid = row[:, None] < rows
    value = tl.load(query + offset, valid, 0)
    # Load the two [out, in] weight matrices transposed for tl.dot.
    weight_offset = channel[:, None] + channel[None, :] * 64

    up = tl.load(up_weight + weight_offset)
    bias = tl.load(up_bias + channel).to(tl.float32)
    hidden = _bias_epilogue(
        tl.dot(value, up, out_dtype=tl.float32), bias[None, :]
    ).to(tl.bfloat16)
    hidden = hidden.to(tl.float32)
    activated = (
        0.5 * hidden * (1.0 + libdevice.erf(hidden * 0.7071067811865476))
    ).to(tl.bfloat16)

    down = tl.load(down_weight + weight_offset)
    bias = tl.load(down_bias + channel).to(tl.float32)
    gate = _bias_epilogue(
        tl.dot(activated, down, out_dtype=tl.float32), bias[None, :]
    ).to(tl.bfloat16)
    scale = tl.load(head_scale + row % 4, row < rows, 0)
    length = tl.full((), log_length, tl.float32).to(tl.bfloat16).to(tl.float32)
    scaled = value.to(tl.float32) * length * scale[:, None]
    result = scaled * (1.0 + libdevice.tanh(gate.to(tl.float32)))
    tl.store(output + offset, result, valid)


def gated_query(
    query: Tensor,
    up_weight: Tensor,
    up_bias: Tensor,
    down_weight: Tensor,
    down_bias: Tensor,
    head_scale: Tensor,
    key_len: int,
) -> Tensor:
    """Run the gate and scaling for contiguous four-head BF16 queries."""
    output = torch.empty_like(query)
    rows = query.numel() // 64
    block_rows = 32
    grid = ((rows + block_rows - 1) // block_rows,)
    cast(Any, _gated_query_kernel)[grid](
        query,
        up_weight.to(torch.bfloat16),
        up_bias.to(torch.bfloat16),
        down_weight.to(torch.bfloat16),
        down_bias.to(torch.bfloat16),
        head_scale,
        output,
        rows,
        block_rows=block_rows,
        log_length=math.log(key_len),
        num_warps=4,
        enable_fp_fusion=True,
    )
    return output
