# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import copy
import warnings
from typing import cast

import pytest
import torch
from torch.nn import Linear, Sequential

from sdm.models.kumo.tabular.block import KumoTabularTransformerBlock
from sdm.nn import LogScale, PlanarRotation, RMSNorm, RotaryEmbedding
from sdm.testing import withCUDA


@withCUDA
def test_transformer_block(device: torch.device) -> None:
    block = KumoTabularTransformerBlock(
        channels=32,
        num_heads=4,
        query_scaling=LogScale(num_heads=4, device=device),
        device=device,
    )
    query = torch.randn(2, 5, 32, device=device)
    key_value = torch.randn(2, 3, 32, device=device)

    output = block(query=query, key_value=key_value)

    torch.testing.assert_close(output, query, rtol=0, atol=0)


class _Unfused(torch.nn.Module):
    def __init__(self, norm: torch.nn.Module) -> None:
        super().__init__()
        self.norm = norm

    def forward(
        self, x: torch.Tensor, rotation: tuple[torch.Tensor, torch.Tensor]
    ) -> torch.Tensor:
        return self.norm(PlanarRotation("split_half")(x, rotation=rotation))


@withCUDA
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("channels", [128, 256])
def test_transformer_block_rope(
    device: torch.device,
    dtype: torch.dtype,
    channels: int,
) -> None:
    block = KumoTabularTransformerBlock(
        channels=channels,
        num_heads=4,
        query_scaling=LogScale(num_heads=4, device=device),
        device=device,
    )
    with torch.no_grad():
        block.attn.out_lin.weight.normal_(std=0.02)
        cast(Linear, cast(Sequential, block.mlp)[-1]).weight.normal_(std=0.02)

    # Rotation and normalization in separate steps:
    reference = copy.deepcopy(block)
    reference.attn.query_transform = _Unfused(
        cast(RMSNorm, reference.attn.query_transform)
    )
    reference.attn.key_transform = _Unfused(
        cast(RMSNorm, reference.attn.key_transform)
    )
    rope = RotaryEmbedding(channels=channels // 4, device=device)
    query = torch.randn(2, 17, channels, device=device, dtype=dtype)
    key_value = torch.randn(2, 13, channels, device=device, dtype=dtype)
    kwargs = {
        "query_rotation": rope(17),
        "key_rotation": rope(13),
    }

    with (
        warnings.catch_warnings(),
        torch.inference_mode(),
        torch.autocast(device.type, dtype=dtype),
    ):
        if device.type == "cpu":
            warnings.filterwarnings(
                "ignore",
                message=".*Cannot dispatch to fused implementation.*",
                category=UserWarning,
            )
        actual = block(query=query, key_value=key_value, **kwargs)
        expected = reference(query=query, key_value=key_value, **kwargs)

    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
