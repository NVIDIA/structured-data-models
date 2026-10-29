# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import torch
from torch import Tensor

from sdm.prior.tabular.matrix import RandomMatrix


class RandomGaussianMatrix(RandomMatrix):
    """Sample random Gaussian matrices with unit L2 norm per row."""

    def _sample(
        self,
        size: torch.Size | tuple[int, ...],
        dtype: torch.dtype,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        return torch.randn(
            size=size,
            dtype=dtype,
            device="cpu",
            generator=generator,
        )
