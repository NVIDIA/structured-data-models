# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Callable

import pytest
import torch
from torch import Tensor

from sdm.nn import BoundedQASSMax, GatedLogScale, LogScale, QASSMax
from sdm.testing import withCUDA


@withCUDA
@pytest.mark.parametrize(
    "key_len_fn",
    [
        lambda: 4,
        lambda: torch.tensor([[1, 2, 0], [3, 4, 1]]),
        lambda: torch.tensor([[4], [1]], dtype=torch.int32),
    ],
)
def test_qassmax(
    device: torch.device,
    key_len_fn: Callable[[], Tensor | int],
) -> None:
    channels = 2
    num_heads = 3
    module = QASSMax(
        channels=channels,
        num_heads=num_heads,
        hidden_channels=4,
        device=device,
    )

    query = torch.randn(2, 3, num_heads, channels, device=device)

    key_len = key_len_fn()
    if isinstance(key_len, Tensor):
        key_len = key_len.to(device)

    out = module(query, key_len=key_len)
    assert out.shape == query.shape
    assert out.dtype == query.dtype
    assert out.device == query.device


@withCUDA
def test_bounded_qassmax(device: torch.device) -> None:
    scale_limit = 4.0
    gate_limit = 3.0
    module = BoundedQASSMax(
        channels=2,
        num_heads=1,
        hidden_channels=4,
        device=device,
        scale_limit=scale_limit,
        gate_limit=gate_limit,
    )
    for parameter in module.parameters():
        torch.nn.init.ones_(parameter)

    query = torch.tensor([[[-0.5, 2.0]]], device=device)
    out = module(query, key_len=7)

    torch.testing.assert_close(out, query * (scale_limit * gate_limit))


@withCUDA
@pytest.mark.parametrize(
    ("scale_logits", "gate_logits", "expected"),
    [
        pytest.param((100.0, -100.0), (0.0, 0.0), (4.0, 0.25), id="scale"),
        pytest.param((0.0, 0.0), (100.0, -100.0), (3.0, 1.0 / 3.0), id="gate"),
    ],
)
def test_bounded_qassmax(
    device: torch.device,
    scale_logits: tuple[float, float],
    gate_logits: tuple[float, float],
    expected: tuple[float, float],
) -> None:
    module = BoundedQASSMax(
        channels=2,
        num_heads=1,
        device=device,
        scale_limit=4.0,
        gate_limit=3.0,
    )
    with torch.no_grad():
        for mlp, logits in (
            (module.scale, scale_logits),
            (module.gate, gate_logits),
        ):
            final = mlp[-1]
            assert isinstance(final, torch.nn.Linear)
            assert final.bias is not None
            final.weight.zero_()
            final.bias.copy_(final.bias.new_tensor(logits))

    query = torch.ones(1, 1, 2, device=device)
    out = module(query, key_len=7)

    torch.testing.assert_close(out, query.new_tensor([[expected]]))


@withCUDA
@pytest.mark.parametrize(
    "key_len_fn",
    [
        lambda: 4,
        lambda: torch.tensor([[1, 2, 0], [3, 4, 1]]),
    ],
)
def test_log_scale(
    device: torch.device,
    key_len_fn: Callable[[], Tensor | int],
) -> None:
    module = LogScale(num_heads=3, device=device)
    with torch.no_grad():
        module.head_scale.copy_(torch.tensor([0.5, 1.0, 1.5], device=device))

    query = torch.arange(1, 37, dtype=torch.float32, device=device).reshape(
        2, 3, 3, 2
    )
    key_len = key_len_fn()
    if isinstance(key_len, Tensor):
        key_len = key_len.to(device)
        expected_key_len = key_len.float().broadcast_to((2, 3))
    else:
        expected_key_len = torch.full((2, 3), key_len, device=device)

    out = module(query, key_len=key_len)

    expected_scale = expected_key_len.clamp(min=1.0).log()[..., None, None]
    expected_head_scale = module.head_scale[None, None, :, None]
    torch.testing.assert_close(
        out,
        query * expected_scale * expected_head_scale,
    )


@withCUDA
def test_gated_log_scale_forward(device: torch.device) -> None:
    module = GatedLogScale(
        channels=2,
        num_heads=3,
        hidden_channels=4,
        device=device,
    )
    query = torch.ones(2, 3, 3, 2, device=device)
    out = module(query, key_len=7)
    assert out.shape == query.shape
    assert out.dtype == query.dtype
    assert out.device == query.device
