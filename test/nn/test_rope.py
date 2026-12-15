# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import math
from typing import Literal

import pytest
import torch

from sdm.nn import RotaryEmbedding, Rotation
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

    module = RotaryEmbedding(channels=4, layout=layout, device=device)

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

    out = module(x)
    torch.testing.assert_close(out, expected)

    with pytest.raises(ValueError, match="Expected 4 channels"):
        module(torch.randn(2, 4, 3, 2, device=device))

    with pytest.raises(ValueError, match="'channels' must be even"):
        RotaryEmbedding(channels=3, layout=layout, device=device)


@withCUDA
@pytest.mark.parametrize("layout", ["split_half", "interleaved"])
def test_partial_rope(
    device: torch.device,
    layout: Literal["split_half", "interleaved"],
) -> None:
    partial = RotaryEmbedding(
        channels=16,
        layout=layout,
        theta=100,
        partial_rotary_factor=0.25,
        device=device,
    )
    reference = RotaryEmbedding(
        channels=4,
        layout=layout,
        theta=100,
        device=device,
    )
    x = torch.randn(2, 5, 3, 16, device=device)

    output = partial(x)
    assert torch.equal(output[..., 4:], x[..., 4:])
    expected_prefix = reference(x[..., :4])
    torch.testing.assert_close(output[..., :4], expected_prefix)


@withCUDA
def test_rope_inv_freq_and_rotation(device: torch.device) -> None:
    ladder = 1.0 / (10_000 ** (torch.arange(0, 8, 2, device=device) / 8))
    module = RotaryEmbedding(
        channels=8,
        layout="split_half",
        inv_freq=ladder[1::2],
        device=device,
    )
    assert module.rotary_channels == 4
    x = torch.randn(2, 5, 3, 8, device=device)
    pos = torch.randint(0, 10, (2, 5), device=device)

    # Explicit inverse frequencies rotate the leading channel pairs:
    out = module(x, pos=pos)
    assert torch.equal(out[..., 4:], x[..., 4:])
    angle = pos[..., None].float() * ladder[1::2]  # [2, 5, 2]
    cos, sin = angle.cos()[..., None, :], angle.sin()[..., None, :]
    x1, x2 = x[..., :2], x[..., 2:4]
    expected = torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], -1)
    torch.testing.assert_close(out[..., :4], expected)

    # Rotations replace positions, also with per-head angles:
    rotation = Rotation.from_angle(angle[..., None, :])
    torch.testing.assert_close(module(x, pos=rotation), out)
    per_head = Rotation.from_angle(torch.randn(2, 5, 3, 2, device=device))
    for h in range(3):
        torch.testing.assert_close(
            module(x, pos=per_head)[..., h, :],
            module(
                x[..., h : h + 1, :],
                pos=Rotation(*(t[..., h : h + 1, :] for t in per_head)),
            )[..., 0, :],
        )

    # Missing head dimensions and transposed positions are not broadcast:
    with pytest.raises(ValueError, match="Expected a rotation"):
        module(x, pos=Rotation(*(t[..., 0, :] for t in per_head)))
    with pytest.raises(ValueError, match="Expected a rotation"):
        module(x, pos=Rotation.from_angle(torch.randn(2, 5, 3, 4)))
    with pytest.raises(ValueError, match="Expected positions"):
        module(x, pos=pos.T)
    with pytest.raises(ValueError, match="Expected a rotation"):
        module(x, pos=Rotation(cos=rotation.cos, sin=per_head.sin))


@withCUDA
def test_rope_rounding(device: torch.device) -> None:
    module = RotaryEmbedding(channels=8, layout="split_half", device=device)
    x = torch.randn(2, 5, 3, 8, device=device)
    pos = torch.randint(0, 100, (2, 5), device=device)
    rotation = module.rotation(pos)
    cos, sin = rotation
    x1, x2 = x.split(4, dim=-1)

    # Positions keep the rounding of `x1 * cos - x2 * sin`, rotations use
    # fused multiply-adds:
    expected = torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], -1)
    torch.testing.assert_close(module(x, pos=pos), expected, rtol=0, atol=0)
    expected = torch.cat(
        [
            torch.addcmul(x1 * cos, x2, sin, value=-1),
            torch.addcmul(x2 * cos, x1, sin),
        ],
        dim=-1,
    )
    torch.testing.assert_close(
        module(x, pos=rotation), expected, rtol=0, atol=0
    )
