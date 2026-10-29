# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from abc import ABC, abstractmethod

import torch
from torch import Tensor


class RandomMatrix(ABC):
    """Base class for sampling random matrices with unit L2 norm per row."""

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
        """Sample random matrices with each row normalized to L2 norm 1.

        Args:
            size: Output shape ``[..., M, N]`` with ``M`` rows and ``N``
                columns per matrix.
            dtype: Output dtype.
            generator: Pseudorandom generator.

        Returns:
            Random matrices with shape ``size``.
        """
        matrix = self._sample(size, dtype=dtype, generator=generator)
        noise = torch.randn(
            size=size, dtype=dtype, device="cpu", generator=generator
        )
        matrix.add_(noise, alpha=1e-6)
        matrix /= matrix.norm(dim=-1, keepdim=True).clamp(
            min=torch.finfo(dtype).eps
        )
        return matrix
