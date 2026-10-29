# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from sdm.prior.tabular.weights import NormalWeightSampler


@pytest.mark.parametrize("size", [(4, 7), (3, 4, 7)])
def test_normal_weight_sampler(size: tuple[int, ...]) -> None:
    actual = NormalWeightSampler().sample(
        size=size, dtype=torch.float64, generator=torch.Generator()
    )

    generator = torch.Generator()
    expected = torch.randn(size, dtype=torch.float64, generator=generator)
    noise = torch.randn(size, dtype=torch.float64, generator=generator)
    expected.add_(noise, alpha=1e-6)
    expected /= expected.norm(dim=-1, keepdim=True)

    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
