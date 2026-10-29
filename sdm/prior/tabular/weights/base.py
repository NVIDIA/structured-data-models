# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from abc import ABC, abstractmethod

import torch
from torch import Tensor


class WeightSampler(ABC):
    """Base class for sampling weights."""

    @abstractmethod
    def _sample(
        self,
        size: torch.Size | tuple[int, ...],
        dtype: torch.dtype,
        generator: torch.Generator | None = None,
    ) -> Tensor: ...

    def sample(
        self,
        size: torch.Size | tuple[int, ...],
        dtype: torch.dtype,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        """L2-normalize sampled weights over the last dimension.

        Args:
            size: Output shape; the last dimension contains each weight vector.
            dtype: Output dtype.
            generator: Pseudorandom generator.

        Returns:
            Sampled weights with shape ``size``.
        """
        weight = self._sample(size, dtype=dtype, generator=generator)
        noise = torch.randn(
            size=size, dtype=dtype, device="cpu", generator=generator
        )
        weight.add_(noise, alpha=1e-6)
        weight /= weight.norm(dim=-1, keepdim=True).clamp(
            min=torch.finfo(dtype).eps
        )
        return weight
