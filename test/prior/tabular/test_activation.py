# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from sdm.prior import HP, Correlated, LogUniform, Uniform
from sdm.prior.tabular.activation import (
    RandomAffineActivation,
    TanhActivation,
)


@pytest.mark.parametrize("scale", [None, 2.0, Uniform(1.0, 3.0)])
def test_random_affine_activation(scale: HP[float] | float | None) -> None:
    x = torch.arange(128, dtype=torch.float32).reshape(32, 4)
    activation = RandomAffineActivation(TanhActivation(), scale=scale)
    actual = activation.forward(x, generator=torch.Generator())

    generator = torch.Generator()
    std, mean = torch.std_mean(x, dim=0, keepdim=True, correction=0)
    expected = (x - mean) / (std + 1e-4)
    scale = HP.from_value(
        Correlated(LogUniform(1.0, 10.0)) if scale is None else scale
    ).sample(generator=generator)
    rows = torch.randint(high=32, size=(1, 4), generator=generator)
    center = expected.gather(dim=0, index=rows)
    expected = (scale * (expected - center)).tanh()
    std, mean = torch.std_mean(expected, dim=0, keepdim=True, correction=0)
    expected = (expected - mean) / (std + 1e-4)

    torch.testing.assert_close(actual, expected)
