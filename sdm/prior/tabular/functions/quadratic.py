# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import torch
from torch import Tensor

from sdm.prior.tabular.functions import RandomFunction
from sdm.prior.tabular.weights import NormalWeightSampler, WeightSampler


class RandomQuadratic(RandomFunction):
    """Apply a random quadratic function.

    Args:
        max_channels: Maximum number of input channels used in the quadratic
            form.
        weight_sampler: Weight sampler. Defaults to normalized Gaussian
            weights.
    """

    def __init__(
        self,
        max_channels: int = 20,
        weight_sampler: WeightSampler | None = None,
    ) -> None:
        self.max_channels = max_channels
        self.weight_sampler = weight_sampler or NormalWeightSampler()

    def forward(  # noqa: D102
        self,
        x: Tensor,
        out_channels: int,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        num_rows, in_channels = x.size()

        # Subsample input channels to keep the quadratic form small:
        perm = torch.randperm(
            n=in_channels,
            device=x.device,
            generator=generator,
        )[: self.max_channels]
        x = x[..., perm]

        # Append a bias channel:
        ones = x.new_ones((num_rows, 1))
        x = torch.cat([x, ones], dim=-1)

        weight = self.weight_sampler.sample(
            size=(out_channels, x.size(-1), x.size(-1)),
            dtype=x.dtype,
            generator=generator,
        )

        return torch.einsum("rj,ijk,rk->ri", x, weight, x)
