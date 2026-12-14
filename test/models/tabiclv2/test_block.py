# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from typing import Any, cast
from unittest.mock import patch

import pytest
import torch
from torch import Tensor

from sdm.models.tabiclv2.block import TabICLv2TransformerBlock
from sdm.nn import RotaryEmbedding, TransformerBlock
from sdm.testing import onlyCUDA


@onlyCUDA
@pytest.mark.parametrize(
    "target",
    [
        "query_norm",
        "attn",
        "attn.qkv_lin",
        "attn.query_transform",
        "attn.out_lin",
        "mlp",
        "mlp.0",
        "mlp.1",
    ],
)
def test_transformer_forward_hooks(target: str) -> None:
    block = TabICLv2TransformerBlock(
        channels=128,
        num_heads=8,
        norm_bias=True,
        qassmax=True,
        rope=RotaryEmbedding(channels=16, layout="split_half", device="cuda"),
        device="cuda",
    )
    with torch.no_grad():
        last = cast(torch.nn.Linear, block.get_submodule("mlp.3"))
        last.weight.normal_(std=0.02)
        last.bias.normal_(std=0.02)
        block.attn.out_lin.weight.normal_(std=0.02)
    x = torch.randn(128, 68, 128, device="cuda", dtype=torch.float16)

    def modify(module: torch.nn.Module, args: Any, output: Tensor) -> Tensor:
        return output * 0.5 + 0.1

    handle = block.get_submodule(target).register_forward_hook(modify)
    try:
        with (
            torch.inference_mode(),
            torch.autocast("cuda", dtype=torch.float16),
        ):
            actual = block(x)
            with patch.object(
                TabICLv2TransformerBlock, "_forward", TransformerBlock._forward
            ):
                expected = block(x)
        torch.testing.assert_close(actual, expected, rtol=5e-3, atol=5e-3)
    finally:
        handle.remove()


@onlyCUDA
def test_transformer_parameter_update() -> None:
    block = TabICLv2TransformerBlock(
        channels=128, num_heads=8, norm_bias=True, qassmax=False, device="cuda"
    )
    x = torch.randn(8, 8209, 128, device="cuda", dtype=torch.float16)
    context = torch.randn(8, 128, 128, device="cuda", dtype=torch.float16)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        block.attn.out_lin.weight.normal_(std=0.02)
        before = block(x, context)
        block.attn.qkv_lin.weight.zero_()
        block.attn.qkv_lin.bias.zero_()
        block.attn.out_lin.bias.zero_()
        after = block(x, context)
    assert not torch.allclose(before, after)
    torch.testing.assert_close(after, x, rtol=0, atol=0)


@onlyCUDA
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize("inplace", [False, True])
@pytest.mark.parametrize("hook", [False, True])
def test_large_cross_attention_query_independence(
    dtype: torch.dtype, inplace: bool, hook: bool
) -> None:
    block = TabICLv2TransformerBlock(
        channels=128,
        num_heads=8,
        norm_bias=True,
        qassmax=False,
        device="cuda",
    )
    with torch.no_grad():
        block.attn.out_lin.weight.normal_(std=0.02)
        last = cast(torch.nn.Linear, block.get_submodule("mlp.3"))
        last.weight.normal_(std=0.02)
        last.bias.normal_(std=0.02)
    if hook:
        block.attn.sdpa.register_forward_hook(
            lambda module, args, output: output * 0.5 + 0.1
        )
    query = torch.randn(8, 8209, 128, device="cuda", dtype=dtype)
    context = torch.randn(8, 128, 128, device="cuda", dtype=dtype)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        expected = torch.cat(
            [block(part, context) for part in query.chunk(2, dim=-2)], dim=-2
        )
        actual = block(query, context, out=query if inplace else None)
    torch.testing.assert_close(actual, expected, rtol=4e-3, atol=4e-3)


@onlyCUDA
def test_large_cross_attention_dropout() -> None:
    block = TabICLv2TransformerBlock(
        channels=128,
        num_heads=8,
        norm_bias=True,
        qassmax=False,
        device="cuda",
    )
    with torch.no_grad():
        block.attn.out_lin.weight.normal_(std=0.02)
    block.attn.sdpa.dropout = 0.25
    query = torch.randn(8, 8209, 128, device="cuda", dtype=torch.float16)
    context = torch.randn(8, 128, 128, device="cuda", dtype=torch.float16)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        state = torch.cuda.get_rng_state(query.device)
        actual = block(query, context)
        torch.cuda.set_rng_state(state, query.device)
        handle = block.attn.sdpa.register_forward_hook(
            lambda module, args, output: output
        )
        try:
            expected = block(query, context)
        finally:
            handle.remove()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
