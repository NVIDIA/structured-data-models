# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from abc import ABC, abstractmethod

import torch
from torch import Tensor


class NumericalConverter(ABC):
    """Convert latent channels to numerical column values."""

    def sample_num_channels(
        self,
        num_columns: int,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        """Sample how many node channels each column reads.

        Args:
            num_columns: Number of columns.
            generator: Pseudorandom generator.
        """
        return torch.ones(num_columns, dtype=torch.long, device="cpu")

    @abstractmethod
    def forward(
        self,
        slices: Tensor,  # [num_cols, channels, batch_size, num_rows]
        generator: torch.Generator | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Return column values and the slices read by child nodes.

        Args:
            slices: Column slices with shape ``[C, H, B, R]`` for columns,
                channels, datasets, and rows; ``H`` may be ragged.
            generator: Pseudorandom generator.

        Returns:
            Column values with shape ``[C, B, R]`` and the slices read
            by child nodes with shape ``[C, H, B, R]``; ``H`` may be ragged.
        """
        ...


class CategoricalConverter(ABC):
    """Convert latent channels to category indices."""

    @abstractmethod
    def forward(
        self,
        slices: Tensor,  # [num_cols, num_categories, batch_size, num_rows]
        generator: torch.Generator | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Return category indices and the slices read by child nodes.

        Args:
            slices: Column slices with shape ``[C, K, B, R]`` for columns,
                categories, datasets, and rows; ``K`` may be ragged.
            generator: Pseudorandom generator.

        Returns:
            Category indices with shape ``[C, B, R]`` and the slices read
            by child nodes with shape ``[C, K, B, R]``; ``K`` may be ragged.
        """
        ...
