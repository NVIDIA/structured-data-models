# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from typing import NamedTuple

import numpy as np
import torch

from sdm import TableTensor
from sdm.prior import Prior


class SamplingGroup(NamedTuple):
    samples: list[tuple[TableTensor, TableTensor]]
    train_size: int


def sample_group(
    prior: Prior,
    *,
    num_rows: int,
    group_size: int,
    min_train_size: float,
    max_train_size: float,
    rng: np.random.Generator,
    generator: torch.Generator | None = None,
    device: torch.device | str | None = None,
) -> SamplingGroup:
    """Sample one group of table pairs with a shared context/query split."""
    fraction = rng.uniform(low=min_train_size, high=max_train_size)
    split = min(max(int(num_rows * fraction), 1), num_rows - 1)
    samples = []
    while len(samples) < group_size:
        sample = prior.sample(
            num_rows=num_rows,
            generator=generator,
            device=device,
        )
        if sample is not None:
            samples.append(sample)
    return SamplingGroup(samples=samples, train_size=split)
