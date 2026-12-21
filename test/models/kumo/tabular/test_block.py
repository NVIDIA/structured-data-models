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


def test_cpu_auto_batch_limit() -> None:
    block = KumoTabularTransformerBlock(
        channels=256, num_heads=4, query_scaling=None
    )

    limit = block.auto_batch_size_limit(
        device=torch.device("cpu"), element_size=4, query_length=54
    )

    assert 0 < limit < 4000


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
    rope = RotaryEmbedding(
        channels=channels // 4,
        requires_grad=False,
        device=device,
    )
    with torch.no_grad():
        block.attn.out_lin.weight.normal_(std=0.02)
        cast(Linear, cast(Sequential, block.mlp)[-1]).weight.normal_(std=0.02)

    reference = copy.deepcopy(block)
    reference.attn.query_transform = Sequential(
        PlanarRotation("split_half"),
        cast(RMSNorm, reference.attn.query_transform),
    )
    reference.attn.key_transform = Sequential(
        PlanarRotation("split_half"),
        cast(RMSNorm, reference.attn.key_transform),
    )
    block.load_state_dict(reference.state_dict(), strict=True)
    query = torch.randn(2, 17, channels, device=device, dtype=dtype)
    key_value = torch.randn(2, 13, channels, device=device, dtype=dtype)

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
        actual = block(
            query=query,
            key_value=key_value,
            query_rotation=rope(17),
            key_rotation=rope(13),
        )
        expected = reference(
            query=query,
            key_value=key_value,
            query_rotation=rope(17),
            key_rotation=rope(13),
        )

    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
