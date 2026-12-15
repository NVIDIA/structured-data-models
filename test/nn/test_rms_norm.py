# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import warnings
from collections.abc import Callable

import pytest
import torch

from sdm.nn import PlanarRotation, RMSNorm, RotaryEmbedding
from sdm.testing import withCUDA


@withCUDA
@pytest.mark.parametrize(("affine", "eps"), [(False, 1e-6), (True, None)])
@pytest.mark.parametrize(
    ("normalized_shape", "dtype", "autocast"),
    [
        (64, torch.float32, False),
        ([2, 32], torch.float32, True),
        (32, torch.bfloat16, True),
        (64, torch.bfloat16, True),
        (128, torch.bfloat16, True),
        (256, torch.bfloat16, True),
        (512, torch.bfloat16, True),
    ],
)
def test_rms_norm(
    device: torch.device,
    affine: bool,
    eps: float | None,
    normalized_shape: int | list[int],
    dtype: torch.dtype,
    autocast: bool,
    assert_close_ulp: Callable[[torch.Tensor, torch.Tensor], None],
) -> None:
    reference = torch.nn.RMSNorm(
        normalized_shape=normalized_shape,
        eps=eps,
        elementwise_affine=affine,
        device=device,
    )
    if reference.weight is not None:
        with torch.no_grad():
            reference.weight.uniform_(-2, 2)
    norm = RMSNorm(
        normalized_shape=normalized_shape,
        eps=eps,
        elementwise_affine=affine,
        device=device,
    )
    norm.load_state_dict(reference.state_dict())
    reference.load_state_dict(norm.state_dict())
    x = torch.randn(
        2, 17, *reference.normalized_shape, device=device, dtype=dtype
    )
    x[0, 0] = 0
    x[0, 1] *= 1e-6

    with (
        warnings.catch_warnings(),
        torch.inference_mode(),
        torch.autocast(device.type, dtype=torch.bfloat16, enabled=autocast),
    ):
        if device.type == "cpu":
            warnings.filterwarnings(
                "ignore",
                message=".*Cannot dispatch to fused implementation.*",
                category=UserWarning,
            )
        actual = norm(x)
        expected = reference(x)
    if (
        autocast
        and device.type == "cuda"
        and isinstance(normalized_shape, int)
    ):
        expected = expected.to(torch.bfloat16)
        assert_close_ulp(actual, expected)
        torch.testing.assert_close(
            actual[0, 0], expected[0, 0], rtol=0, atol=0
        )
    else:
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@withCUDA
@pytest.mark.parametrize("partial_rotary_factor", [1.0, 0.5])
@pytest.mark.parametrize(
    ("dtype", "autocast"),
    [
        (torch.float16, True),
        (torch.bfloat16, True),
        (torch.float32, True),
        (torch.float32, False),
    ],
)
@pytest.mark.parametrize("channels", [24, 32, 64])
def test_rms_norm_rotation(
    device: torch.device,
    partial_rotary_factor: float,
    dtype: torch.dtype,
    autocast: bool,
    channels: int,
) -> None:
    rope = RotaryEmbedding(
        channels=int(channels * partial_rotary_factor),
        device=device,
    )
    rotary = PlanarRotation("split_half")
    norm = RMSNorm(channels, eps=1e-6, elementwise_affine=False, device=device)
    x = torch.randn(2, 17, 3, channels, device=device, dtype=dtype)
    autocast_dtype = dtype if dtype != torch.float32 else torch.float16

    with (
        torch.inference_mode(),
        torch.autocast(device.type, dtype=autocast_dtype, enabled=autocast),
    ):
        rotation = rope(17)
        actual = norm(x, rotation=rotation)
        expected = norm(rotary(x, rotation=rotation))

    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@withCUDA
def test_rms_norm_rotation_grad(device: torch.device) -> None:
    rope = RotaryEmbedding(channels=32, device=device)
    rotary = PlanarRotation("split_half")
    norm = RMSNorm(32, eps=1e-6, device=device)
    x = torch.randn(2, 5, 3, 32, device=device, requires_grad=True)

    with torch.autocast(device.type, dtype=torch.bfloat16):
        rotation = rope(5)
        actual = norm(x, rotation=rotation)
        expected = norm(rotary(x, rotation=rotation))

    inputs = (x, rope.inv_freq, norm.weight)
    actual_grads = torch.autograd.grad(actual.sum(), inputs, retain_graph=True)
    expected_grads = torch.autograd.grad(expected.sum(), inputs)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(actual_grads, expected_grads, rtol=0, atol=0)


@withCUDA
def test_rms_norm_rotation_empty(device: torch.device) -> None:
    rotation = RotaryEmbedding(channels=32, device=device)(0)
    norm = RMSNorm(32, eps=1e-6, device=device)
    x = torch.empty(2, 0, 3, 32, device=device)

    with torch.inference_mode(), torch.autocast(device.type):
        actual = norm(x, rotation=rotation)
        expected = norm(PlanarRotation("split_half")(x, rotation=rotation))

    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@withCUDA
@pytest.mark.parametrize("autocast", [False, True])
@pytest.mark.parametrize("inference", [False, True])
def test_rms_norm_casts_to_autocast(
    device: torch.device,
    autocast: bool,
    inference: bool,
) -> None:
    norm = RMSNorm(32, device=device)
    x = torch.randn(4, 32, device=device)
    with (
        warnings.catch_warnings(),
        torch.inference_mode(inference),
        torch.autocast(device.type, dtype=torch.bfloat16, enabled=autocast),
    ):
        warnings.simplefilter("ignore", UserWarning)
        expected = norm(x).dtype == torch.bfloat16
        assert RMSNorm.casts_to_autocast(x) == expected
