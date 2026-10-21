# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Iterator
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import torch
from torch.utils.data import IterableDataset

from sdm import TableTensor
from sdm.prior import Prior


class SamplingGroup(NamedTuple):
    samples: list[tuple[TableTensor, TableTensor]]
    train_size: int


@dataclass
class PriorDataset(IterableDataset[list[SamplingGroup]]):
    """Yield batches with shared row counts and a context split per group."""

    prior: Prior
    min_rows: int
    max_rows: int
    min_train_size: float
    max_train_size: float
    batch_size: int = 1
    group_size: int = 1
    log_rows: bool = False
    seed: int = 0
    generator: torch.Generator | None = None
    device: torch.device | str | None = None

    def __post_init__(self) -> None:
        if (
            self.batch_size <= 0
            or self.group_size <= 0
            or self.batch_size % self.group_size
        ):
            raise ValueError(
                "batch_size must be positive and divisible by group_size"
            )

    def __iter__(self) -> Iterator[list[SamplingGroup]]:
        # Sample layouts on CPU, independently of prior draws and retries.
        rng = np.random.default_rng(self.seed)
        while True:
            if self.min_rows == self.max_rows:
                rows = self.min_rows
            elif self.log_rows:
                low, high = np.log(self.min_rows), np.log(self.max_rows)
                rows = int(np.exp(rng.uniform(low, high)))
            else:
                rows = int(rng.integers(self.min_rows, self.max_rows + 1))

            groups = []
            for _ in range(self.batch_size // self.group_size):
                fraction = rng.uniform(
                    low=self.min_train_size,
                    high=self.max_train_size,
                )
                split = min(max(int(rows * fraction), 1), rows - 1)
                samples = []
                while len(samples) < self.group_size:
                    sample = self.prior.sample(
                        num_rows=rows,
                        generator=self.generator,
                        device=self.device,
                    )
                    if sample is not None:
                        samples.append(sample)
                groups.append(SamplingGroup(samples=samples, train_size=split))
            yield groups
