# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import math
from typing import Literal

import pytest
import torch

from sdm.nn import PlanarRotation, RotaryEmbedding
from sdm.testing import withCUDA


@withCUDA
@pytest.mark.parametrize("layout", ["split_half", "interleaved"])
def test_rope(
    device: torch.device,
    layout: Literal["split_half", "interleaved"],
) -> None:
    if layout == "split_half":
        expected = torch.tensor(
            [
                [[1.0, 2.0, 3.0, 4.0]],
                [[-3.0, 2.0, 1.0, 4.0]],
                [[-1.0, 2.0, -3.0, 4.0]],
            ],
            device=device,
        )
    else:
        expected = torch.tensor(
            [
                [[1.0, 2.0, 3.0, 4.0]],
                [[-2.0, 1.0, 3.0, 4.0]],
                [[-1.0, -2.0, 3.0, 4.0]],
            ],
            device=device,
        )

    module = RotaryEmbedding(channels=4, device=device)

    with torch.no_grad():
        inv_freq = torch.tensor([math.pi / 2, 0], device=device)
        module.inv_freq.copy_(inv_freq)

    x = torch.tensor(
        [
            [[1.0, 2.0, 3.0, 4.0]],
            [[1.0, 2.0, 3.0, 4.0]],
            [[1.0, 2.0, 3.0, 4.0]],
        ],
        device=device,
    )

    out = PlanarRotation(layout)(x, rotation=module(3))
    torch.testing.assert_close(out, expected)


@withCUDA
@pytest.mark.parametrize("layout", ["split_half", "interleaved"])
def test_partial_rope(
    device: torch.device,
    layout: Literal["split_half", "interleaved"],
) -> None:
    rope = RotaryEmbedding(channels=4, theta=100, device=device)
    rotary = PlanarRotation(layout)
    x = torch.randn(2, 5, 3, 16, device=device)

    output = rotary(x, rotation=rope(5))
    assert torch.equal(output[..., 4:], x[..., 4:])
    expected_prefix = rotary(x[..., :4], rotation=rope(5))
    torch.testing.assert_close(output[..., :4], expected_prefix)


def test_rope_inv_freq() -> None:
    inv_freq = torch.tensor([1.0, 0.5])
    module = RotaryEmbedding(channels=4, inv_freq=inv_freq)

    cos, sin = module(torch.tensor([2.0]))
    torch.testing.assert_close(cos.flatten(), (2 * inv_freq).cos())
    torch.testing.assert_close(sin.flatten(), (2 * inv_freq).sin())

    with pytest.raises(ValueError, match="'inv_freq' must have 4 values"):
        RotaryEmbedding(channels=8, inv_freq=inv_freq)
