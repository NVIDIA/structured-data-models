# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import abc

import torch

from sdm import TableTensor


class Prior(abc.ABC):
    """Sample synthetic feature and target tables."""

    @abc.abstractmethod
    def sample(
        self,
        num_rows: int,
        *,
        generator: torch.Generator | None = None,
        device: torch.device | str | None = None,
    ) -> tuple[TableTensor, TableTensor] | None:
        """Draw one task before splitting its context and query rows.

        Args:
            num_rows: Number of rows in the sampled task.
            generator: Pseudorandom generator on the sampling device.
            device: Sampling device. Defaults to CPU.

        Returns:
            Features of shape ``[R, C]`` and targets of shape ``[R, 1]``,
            where ``R`` is the row count and ``C`` is the feature count.
            Classification targets are categorical; regression targets are
            numerical. Return ``None`` for an expected rejected draw.
        """
