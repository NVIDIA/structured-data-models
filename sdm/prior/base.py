# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import abc

import torch

from sdm import TableTensor


class Prior(abc.ABC):
    """Sample synthetic datasets."""

    @abc.abstractmethod
    def sample(
        self,
        num_rows: int,
        *,
        generator: torch.Generator | None = None,
    ) -> tuple[TableTensor, TableTensor] | None:
        """Sample a synthetic dataset.

        Args:
            num_rows: Number of rows in the dataset.
            generator: Pseudorandom generator.

        Returns:
            Features of shape ``[R, C]`` and targets of shape ``[R, 1]``,
            where ``R`` is the row count and ``C`` is the feature count.
            Classification targets are categorical; regression targets are
            numerical. Return ``None`` for an expected rejected draw.
        """
