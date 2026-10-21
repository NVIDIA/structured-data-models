# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Iterator
from dataclasses import dataclass

import torch
from torch.utils.data import IterableDataset

from sdm import TableTensor
from sdm.prior import Prior


@dataclass
class PriorDataset(IterableDataset[tuple[TableTensor, TableTensor, int]]):
    """Yield prior samples with their context/query split."""

    prior: Prior
    num_rows: int
    train_size: int
    generator: torch.Generator | None = None
    device: torch.device | str | None = None

    def __iter__(self) -> Iterator[tuple[TableTensor, TableTensor, int]]:
        while True:
            sample = self.prior.sample(
                num_rows=self.num_rows,
                generator=self.generator,
                device=self.device,
            )
            if sample is not None:
                x, y = sample
                yield x, y, self.train_size
