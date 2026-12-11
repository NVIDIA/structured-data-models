# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import math
from typing import Literal

import pytest
import torch

from sdm.nn import RotaryEmbedding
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
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_rope_repeated_lengths_and_parameter_updates(
    device: torch.device,
    dtype: torch.dtype,
) -> None:
    module = RotaryEmbedding(channels=16, layout="split_half", device=device)
    with torch.inference_mode():
        for length in (68, 4, 17, 128, 4):
            x = torch.randn(2, length, 8, 16, device=device, dtype=dtype)
            pos = torch.arange(length, device=device)
            torch.testing.assert_close(module(x), module(x, pos=pos))
        module.inv_freq.mul_(0.75)
        torch.testing.assert_close(module(x), module(x, pos=pos))
        state = module.state_dict()
        restored = RotaryEmbedding(
            channels=16, layout="split_half", device=device
        )
        restored.load_state_dict(state)
        torch.testing.assert_close(restored(x), module(x, pos=pos))
