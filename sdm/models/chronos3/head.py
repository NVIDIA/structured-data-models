# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import math
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.nn import SiLU

from sdm.nn import ResidualMLP

QUANTILES = (
    0.001,
    0.005,
    *[i / 100 for i in range(1, 100)],
    0.995,
    0.999,
)


class QuantileHead(ResidualMLP):
    """Non-crossing quantiles of forecast patches.

    Quantiles are predicted as softplus increments from the median.
    """

    increments: Tensor

    def __init__(
        self,
        channels: int,
        hidden_channels: int,
        patch_size: int,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        factory_kwargs: dict[str, Any] = {"device": device, "dtype": dtype}
        super().__init__(
            in_channels=channels,
            hidden_channels=hidden_channels,
            out_channels=len(QUANTILES) * patch_size,
            activation=SiLU(),
            **factory_kwargs,
        )
        self.patch_size = patch_size
        self.register_buffer("increments", _quantile_increments().to(device))

    def forward(
        self,
        x: Tensor,  # [..., N, D]
    ) -> Tensor:  # [..., Q, N * P]
        """The forward pass.

        Args:
            x: The patch embeddings with shape ``[..., N, D]``.

        Returns:
            The quantiles with shape ``[..., Q, N * P]``.
        """
        out = super().forward(x).float()  # [..., N, Q * P]
        out = out.unflatten(-1, (len(QUANTILES), self.patch_size))
        out = out.transpose(-3, -2).flatten(-2)  # [..., Q, N * P]
        median = QUANTILES.index(0.5)
        center = out[..., median : median + 1, :]
        steps = F.softplus(out) * self.increments[:, None]
        upper = center + steps[..., median + 1 :, :].cumsum(dim=-2)
        lower = center - steps[..., :median, :].flip(-2).cumsum(-2).flip(-2)
        return torch.cat([lower, center, upper], dim=-2)


def _quantile_increments() -> Tensor:  # [Q]
    """Scales of the softplus increments from the median quantile.

    The scales are gaps of standard normal quantiles, and positive increments
    keep predicted quantiles from crossing.
    """
    levels = torch.tensor(QUANTILES, dtype=torch.float64)
    gaps = torch.special.ndtri(levels).diff() / math.log(2.0)
    median = QUANTILES.index(0.5)
    return torch.cat([gaps[:median], gaps.new_zeros(1), gaps[median:]]).float()
