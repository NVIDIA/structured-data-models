# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import torch
from torch import Tensor

from sdm.prior import HP, Correlated, LogUniform
from sdm.prior.tabular.activation import Activation


class RandomAffineActivation(Activation):
    """Apply an activation at a random center and scale.

    Input and output channels are standardized over rows.

    Args:
        activation: Activation applied to the centered and scaled values.
        scale: Fixed or sampled scale. Defaults to correlated sampling
            using ``LogUniform(1.0, 10.0)``.
    """

    def __init__(
        self,
        activation: Activation,
        *,
        scale: HP[float] | float | None = None,
    ) -> None:
        self.activation = activation
        self.scale = HP.from_value(
            Correlated(
                hp=LogUniform(1.0, 10.0),
                key="RandomAffineActivation.scale",
            )
            if scale is None
            else scale
        )

    def forward(  # noqa: D102
        self,
        x: Tensor,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        num_rows, channels = x.size()

        # Standardize each channel over rows:
        std, mean = torch.std_mean(x, dim=0, keepdim=True, correction=0)
        x = (x - mean) / (std + 1e-4)

        # Center each channel on a random row and scale all channels:
        scale = self.scale.sample_batch(size=(), generator=generator).to(
            x.dtype
        )
        rows = torch.randint(
            high=num_rows,
            size=(channels,),
            device=x.device,
            generator=generator,
        )
        center = x[rows, torch.arange(channels, device=x.device)]
        x = scale * (x - center)

        x = self.activation.forward(x, generator=generator)

        # Standardize each channel over rows:
        std, mean = torch.std_mean(x, dim=0, keepdim=True, correction=0)
        return (x - mean) / (std + 1e-4)
