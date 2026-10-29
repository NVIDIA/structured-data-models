# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import torch
from torch import Tensor

from sdm.prior.tabular.weights import WeightSampler


class NormalWeightSampler(WeightSampler):
    """Sample L2-normalized weights from i.i.d. standard normal draws."""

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
