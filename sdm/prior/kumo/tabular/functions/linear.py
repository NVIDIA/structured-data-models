# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import torch
from torch import Tensor

from sdm.prior.kumo.tabular.functions import RandomFunction
from sdm.prior.kumo.tabular.matrix import GaussianMatrix, Matrix


class RandomLinear(RandomFunction):
    """Apply a random linear function.

    Args:
        matrix: Random matrix. Defaults to
            :class:`~sdm.prior.kumo.tabular.matrix.GaussianMatrix`.
    """

    def __init__(self, matrix: Matrix | None = None) -> None:
        self.matrix = matrix or GaussianMatrix()

    def forward(  # noqa: D102
        self,
        x: Tensor,
        out_channels: int,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        _, in_channels = x.size()
        matrix = self.matrix.sample(
            size=(1, out_channels, in_channels),
            dtype=x.dtype,
            generator=generator,
        ).transpose(-2, -1)
        # Preserve the reference accumulation order with a singleton batch.
        return torch.bmm(x.unsqueeze(0), matrix).squeeze(0)
