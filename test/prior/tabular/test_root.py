# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from sdm.prior import HP, LogUniform, Uniform
from sdm.prior.tabular.root import NormalRootSampler


@pytest.mark.parametrize(
    ("mean", "std"),
    [(2.0, 0.5), (Uniform(-2.0, 2.0), LogUniform(0.1, 2.0))],
)
def test_normal_root_sampler(
    mean: HP[float] | float, std: HP[float] | float
) -> None:
    sampler = NormalRootSampler(mean=mean, std=std)
    actual = sampler.sample(
        num_rows=16, channels=3, generator=torch.Generator()
    )

    generator = torch.Generator()
    expected_mean = HP.from_value(mean).sample(generator=generator)
    expected_std = HP.from_value(std).sample(generator=generator)
    expected = expected_mean + expected_std * torch.randn(
        size=(16, 3), device="cpu", generator=generator
    )
    assert actual.shape == (16, 3)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
