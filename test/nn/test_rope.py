# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import math
from typing import Literal

import pytest
import torch

from sdm.nn import Rotary, RotaryEmbedding, Rotation
from sdm.testing import withCUDA


def _rotation(angle: torch.Tensor) -> Rotation:
    return Rotation(cos=angle.cos(), sin=angle.sin())


@withCUDA
@pytest.mark.parametrize("layout", ["split_half", "interleaved"])
def test_rotary(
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

    rope = RotaryEmbedding(channels=4, device=device)
    with torch.no_grad():
        rope.inv_freq.copy_(torch.tensor([math.pi / 2, 0], device=device))
    x = torch.tensor([[[1.0, 2.0, 3.0, 4.0]]], device=device).expand(3, 1, 4)

    rotation = rope(3)
    assert rotation.cos.size() == (3, 1, 2)
    out = Rotary(layout)(x, rotation=rotation)
    torch.testing.assert_close(out, expected)


@withCUDA
@pytest.mark.parametrize("layout", ["split_half", "interleaved"])
def test_rotary_partial(
    device: torch.device,
    layout: Literal["split_half", "interleaved"],
) -> None:
    rope = RotaryEmbedding(channels=4, theta=100, device=device)
    rotary = Rotary(layout)
    x = torch.randn(2, 5, 3, 16, device=device)
    rotation = rope(torch.arange(5, device=device))

    # Rotations rotate the leading channels only:
    out = rotary(x, rotation=rotation)
    assert torch.equal(out[..., 4:], x[..., 4:])
    torch.testing.assert_close(out[..., :4], rotary(x[..., :4], rotation))


@withCUDA
def test_rotary_embedding(device: torch.device) -> None:
    ladder = 1.0 / (10_000 ** (torch.arange(0, 8, 2, device=device) / 8))
    rope = RotaryEmbedding(channels=4, inv_freq=ladder[1::2], device=device)
    rotary = Rotary("split_half")
    x = torch.randn(2, 5, 3, 8, device=device)
    pos = torch.randint(0, 10, (2, 5), device=device)

    # Explicit inverse frequencies rotate by the given angles:
    rotation = rope(pos, dtype=torch.float16)
    assert rotation.cos.size() == (2, 5, 1, 2)
    assert rotation.cos.dtype == torch.float16
    angle = pos[..., None].float() * ladder[1::2]  # [2, 5, 2]
    cos, sin = angle.cos()[..., None, :], angle.sin()[..., None, :]
    x1, x2 = x[..., :2], x[..., 2:4]
    expected = torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], -1)
    out = rotary(x, rotation=rope(pos))
    torch.testing.assert_close(out[..., :4], expected)

    # A sequence length stands for positions `0, ..., S - 1`:
    for t, u in zip(rope(5), rope(torch.arange(5, device=device))):
        assert torch.equal(t, u)

    with pytest.raises(ValueError, match="'inv_freq' must have 2"):
        RotaryEmbedding(channels=4, inv_freq=ladder)


@withCUDA
def test_rotary_per_head(device: torch.device) -> None:
    rotary = Rotary("split_half")
    x = torch.randn(2, 5, 3, 8, device=device)
    per_head = _rotation(torch.randn(2, 5, 3, 2, device=device))

    out = rotary(x, rotation=per_head)
    for h in range(3):
        torch.testing.assert_close(
            out[..., h, :],
            rotary(
                x[..., h : h + 1, :],
                rotation=Rotation(*(t[..., h : h + 1, :] for t in per_head)),
            )[..., 0, :],
        )

    # Missing head dimensions are not broadcast:
    with pytest.raises(ValueError, match="Expected a rotation"):
        rotary(x, rotation=Rotation(*(t[..., 0, :] for t in per_head)))
    with pytest.raises(ValueError, match="Expected a rotation"):
        rotary(
            x, rotation=Rotation(cos=per_head.cos, sin=per_head.sin[..., :1])
        )
    with pytest.raises(ValueError, match="Expected at most 4"):
        rotary(x, rotation=_rotation(torch.randn(2, 5, 3, 5, device=device)))


@withCUDA
def test_rotary_rounding(device: torch.device) -> None:
    x = torch.randn(2, 5, 3, 8, device=device, dtype=torch.float16)
    rotation = RotaryEmbedding(channels=8, device=device)(5)
    cos, sin = (t.half() for t in rotation)
    x1, x2 = x.split(4, dim=-1)

    # Rotations use fused multiply-adds:
    expected = torch.cat(
        [
            torch.addcmul(x1 * cos, x2, sin.neg()),
            torch.addcmul(x2 * cos, x1, sin),
        ],
        dim=-1,
    )
    out = Rotary("split_half")(x, rotation=rotation)
    torch.testing.assert_close(out, expected, rtol=0, atol=0)
