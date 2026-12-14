# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import copy
from typing import Any

import pytest
import torch

from sdm.models.tabiclv2.row_embedding import RowEmbedding
from sdm.nn import Attention
from sdm.testing import withCUDA


@withCUDA
@pytest.mark.parametrize("num_layers", [1, 3])
@pytest.mark.parametrize("grad", [False, True])
@pytest.mark.parametrize("autocast", [False, True])
def test_row_attention_equivalence(
    device: torch.device,
    num_layers: int,
    grad: bool,
    autocast: bool,
) -> None:
    embedding = RowEmbedding(
        num_classes=3,
        channels=16,
        num_layers=num_layers,
        num_heads=2,
        group_size=3,
        num_inducing_points=4,
        num_readout_tokens=2,
        norm_bias=True,
        device=device,
    )
    for module in embedding.modules():
        if isinstance(module, Attention):
            torch.nn.init.normal_(module.out_lin.weight, std=0.1)
    reference = copy.deepcopy(embedding)

    def explicit_key_value(
        module: torch.nn.Module,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> tuple[tuple[Any, ...], dict[str, Any]]:
        # Reproduce the original calls, including the final readout subset.
        if kwargs["key_value"] is None:
            kwargs["key_value"] = kwargs["query"]
        return args, kwargs

    for layer in reference.row_layers:
        layer.register_forward_pre_hook(explicit_key_value, with_kwargs=True)

    x = torch.randn(2, 7, 5, device=device, requires_grad=grad)
    reference_x = x.detach().clone().requires_grad_(grad)
    y = torch.randint(3, (2, 4), device=device)
    dtype = torch.float16 if device.type == "cuda" else torch.bfloat16
    tolerance = 0.02 if autocast else 1e-5
    with (
        torch.set_grad_enabled(grad),
        torch.autocast(device_type=device.type, dtype=dtype, enabled=autocast),
    ):
        out = embedding(x, y)
        expected = reference(reference_x, y)
    assert out.shape == (2, 7, 32)
    torch.testing.assert_close(out, expected, rtol=tolerance, atol=tolerance)

    if grad:
        out.square().mean().backward()
        expected.square().mean().backward()
        torch.testing.assert_close(
            x.grad, reference_x.grad, rtol=tolerance, atol=tolerance
        )
        for actual, expected_parameter in zip(
            embedding.parameters(), reference.parameters(), strict=True
        ):
            torch.testing.assert_close(
                actual.grad,
                expected_parameter.grad,
                rtol=tolerance,
                atol=tolerance,
            )
