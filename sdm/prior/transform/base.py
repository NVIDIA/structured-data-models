# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from abc import ABC, abstractmethod

import torch

from sdm import TableTensor


class PriorTransform(ABC):
    """Transform one synthetic dataset.

    Transforms may modify features and targets or return ``None`` to reject
    the dataset.
    """

    @abstractmethod
    def __call__(
        self,
        x: TableTensor,
        y: TableTensor,
        *,
        generator: torch.Generator | None = None,
    ) -> tuple[TableTensor, TableTensor] | None:
        """Transform features and targets.

        Args:
            x: Feature table of shape ``[R, C]``.
            y: Target table of shape ``[R, 1]``.
            generator: Pseudorandom generator on the tables' device.

        Returns:
            Transformed tables, or ``None`` to reject the dataset.
        """
        ...
