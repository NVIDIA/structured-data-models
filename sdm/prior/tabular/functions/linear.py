# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import torch
from torch import Tensor

from sdm.prior.tabular.functions import RandomFunction
from sdm.prior.tabular.matrix import RandomGaussianMatrix, RandomMatrix


class RandomLinear(RandomFunction):
    """Apply a random linear function.

    Args:
        matrix: Random matrix. Defaults to row-normalized Gaussian matrices.
    """

    def __init__(self, matrix: RandomMatrix | None = None) -> None:
        self.matrix = matrix or RandomGaussianMatrix()

    def forward(  # noqa: D102
        self,
        x: Tensor,
        out_channels: int,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        _, in_channels = x.size()
        # Random matrices need not be symmetric in their last two dimensions.
        # Match TabICLv2 by sampling output rows before transposing.
        matrix = self.matrix.sample(
            size=(out_channels, in_channels),
            dtype=x.dtype,
            generator=generator,
        ).T
        # Preserve the reference accumulation order with a singleton batch.
        return torch.bmm(x.unsqueeze(0), matrix.unsqueeze(0)).squeeze(0)
