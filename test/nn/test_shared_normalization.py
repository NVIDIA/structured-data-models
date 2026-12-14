# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import copy
from typing import Any

import pytest
import torch
from torch import Tensor

from sdm.nn import TransformerBlock
from sdm.testing import withCUDA


def blocks(device: torch.device) -> tuple[TransformerBlock, TransformerBlock]:
    norm = torch.nn.LayerNorm(8, device=device)
    block = TransformerBlock(
        channels=8,
        num_query_heads=2,
        mlp=torch.nn.Identity(),
        query_norm=norm,
        key_value_norm=norm,
        device=device,
    )
    torch.nn.init.normal_(block.attn.out_lin.weight, std=0.2)
    reference = copy.deepcopy(block)
    reference.key_value_norm = copy.deepcopy(reference.query_norm)
    return block, reference


def views(source: Tensor, relation: str) -> tuple[Tensor, Tensor]:
    if relation == "equal":
        return source, source
    if relation == "key-prefix":
        return source, source[..., :3, :]
    if relation == "query-prefix":
        return source[..., :3, :], source
    if relation == "suffix":
        return source, source[..., 3:, :]
    if relation == "strided":
        return source, source[..., ::2, :]
    assert relation == "unrelated"
    return source, -source


@withCUDA
@pytest.mark.parametrize(
    "relation",
    ["equal", "key-prefix", "query-prefix", "suffix", "strided", "unrelated"],
)
@pytest.mark.parametrize("grad", [False, True])
@pytest.mark.parametrize("autocast", [False, True])
def test_shared_normalization(
    device: torch.device, relation: str, grad: bool, autocast: bool
) -> None:
    block, reference = blocks(device)
    source = torch.randn(2, 6, 8, device=device, requires_grad=grad)
    reference_source = source.detach().clone().requires_grad_(grad)
    dtype = torch.float16 if device.type == "cuda" else torch.bfloat16
    with (
        torch.set_grad_enabled(grad),
        torch.autocast(device.type, dtype=dtype, enabled=autocast),
    ):
        actual = block(*views(source, relation))
        expected = reference(*views(reference_source, relation))
    tolerance = 0.02 if autocast else 1e-5
    torch.testing.assert_close(
        actual, expected, rtol=tolerance, atol=tolerance
    )
    if grad:
        actual.square().mean().backward()
        expected.square().mean().backward()
        torch.testing.assert_close(
            source.grad, reference_source.grad, rtol=tolerance, atol=tolerance
        )


@withCUDA
def test_shared_normalization_reinterpreted_dtype(
    device: torch.device,
) -> None:
    block, reference = blocks(device)
    query = torch.randn(2, 6, 8, device=device, dtype=torch.float16)
    key_value = query.view(torch.bfloat16)
    dtype = torch.float16 if device.type == "cuda" else torch.bfloat16
    with torch.no_grad(), torch.autocast(device.type, dtype=dtype):
        actual = block(query, key_value)
        expected = reference(query, key_value)
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("pre_hook", [False, True])
def test_shared_normalization_hooks(pre_hook: bool) -> None:
    block, reference = blocks(torch.device("cpu"))

    def hook(module: torch.nn.Module, args: tuple[Tensor], out: Any) -> Tensor:
        return out + args[0].size(-2) * 0.1

    def before(module: torch.nn.Module, args: tuple[Tensor]) -> tuple[Tensor]:
        x = args[0]
        return (x + (torch.arange(8) == 0) * x.size(-2),)

    for norm in (
        block.query_norm,
        reference.query_norm,
        reference.key_value_norm,
    ):
        assert norm is not None
        if pre_hook:
            norm.register_forward_pre_hook(before)
        else:
            norm.register_forward_hook(hook)
    source = torch.randn(2, 6, 8)
    with torch.no_grad():
        actual = block(source, source[..., :3, :])
        expected = reference(source, source[..., :3, :])
    torch.testing.assert_close(actual, expected)


@pytest.mark.usefixtures("compilation")
def test_shared_normalization_compile() -> None:
    block, reference = blocks(torch.device("cpu"))
    compiled = torch.compile(
        block, backend="eager", fullgraph=True, dynamic=True
    )
    with torch.no_grad():
        for rows, keys in [(6, 3), (9, 5)]:
            source = torch.randn(2, rows, 8)
            actual = compiled(source, source[..., :keys, :])
            expected = reference(source, source[..., :keys, :])
            torch.testing.assert_close(actual, expected)
