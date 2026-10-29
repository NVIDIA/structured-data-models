# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import torch
from torch import Tensor

from sdm.prior.tabular.functions import RandomFunction
from sdm.prior.tabular.weights import NormalWeightSampler, WeightSampler


class RandomLinear(RandomFunction):
    """Apply a random linear function.

    Args:
        weight_sampler: Weight sampler. Defaults to normalized Gaussian
            weights.
    """

    def __init__(self, weight_sampler: WeightSampler | None = None) -> None:
        self.weight_sampler = weight_sampler or NormalWeightSampler()

    def forward(  # noqa: D102
        self,
        x: Tensor,
        out_channels: int,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        _, in_channels = x.size()
        # Weight samplers need not be symmetric in their last two dimensions.
        # Match TabICLv2 by sampling output rows before transposing.
        weight = self.weight_sampler.sample(
            size=(out_channels, in_channels),
            dtype=x.dtype,
            generator=generator,
        ).T
        # Preserve the reference accumulation order with a singleton batch.
        return torch.bmm(x.unsqueeze(0), weight.unsqueeze(0)).squeeze(0)
