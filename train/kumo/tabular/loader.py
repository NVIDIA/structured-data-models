# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import random
from collections.abc import Iterator
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import torch
from torch.utils.data import IterableDataset, get_worker_info

from sdm import Stype, TableTensor
from sdm.prior import Prior
from sdm.processing import Standardize


class SamplingGroup(NamedTuple):
    x: torch.Tensor  # [B, R, padded_columns]
    y: torch.Tensor  # [B, R]
    train_size: int
    categorical_mask: torch.Tensor  # [B, padded_columns]
    num_columns: torch.Tensor  # [B]


@dataclass
class PriorDataset(IterableDataset[list[SamplingGroup]]):
    prior: Prior
    batch_size: int
    group_size: int
    min_rows: int
    max_rows: int
    min_train_size: float
    max_train_size: float
    replay_small: bool
    seed: int
    rank: int
    world_size: int

    def __iter__(self) -> Iterator[list[SamplingGroup]]:
        worker = get_worker_info()
        worker_id = worker.id if worker is not None else 0
        # Layout draws match across ranks; content streams remain distinct.
        rng = np.random.default_rng([self.seed, worker_id])
        seed = self.seed + self.rank + worker_id * self.world_size
        random.seed(seed)
        # Some prior implementations call NumPy's process-global RNG.
        np.random.seed(seed % 2**32)  # noqa: NPY002
        torch.manual_seed(seed)
        generator = torch.Generator().manual_seed(seed)
        while True:
            low, high = self.min_rows, self.max_rows
            if self.replay_small:
                probability = rng.random()
                if probability < 0.05:
                    low = high = min(int(rng.integers(200, 1_000)), high)
                elif probability < 0.3:
                    low, high = min(1_000, high), min(10_000, high)
            if low == high:
                num_rows = low
            else:
                num_rows = int(np.exp(rng.uniform(np.log(low), np.log(high))))
            groups = []
            # Sample and pad each group; normalize on context rows only.
            for _ in range(self.batch_size // self.group_size):
                fraction = rng.uniform(
                    low=self.min_train_size, high=self.max_train_size
                )
                split = min(max(int(num_rows * fraction), 1), num_rows - 1)
                samples = []
                # The prior may reject samples; retry until the group is full.
                while len(samples) < self.group_size:
                    sample = self.prior.sample(
                        num_rows=num_rows,
                        generator=generator,
                        device="cpu",
                    )
                    if sample is not None:
                        samples.append(sample)
                width = max(x.size(-1) for x, _ in samples)
                x_pad = samples[0][0].numerical.new_zeros(
                    self.group_size, num_rows, width
                )
                categorical_mask = torch.zeros(
                    self.group_size,
                    width,
                    dtype=torch.bool,
                    device=x_pad.device,
                )
                num_columns = torch.tensor(
                    [x.size(-1) for x, _ in samples], device=x_pad.device
                )
                targets = []
                for index, (x, y) in enumerate(samples):
                    if not x.active_stypes <= {
                        Stype.numerical,
                        Stype.categorical,
                    }:
                        raise ValueError(
                            "Training features must be numerical "
                            "or categorical"
                        )
                    categorical = x.categorical.code.to(
                        x.numerical.dtype
                    ).masked_fill(x.categorical.code < 0, torch.nan)
                    x_pad[index, :, : x.size(-1)] = torch.cat(
                        (x.numerical, categorical), dim=-1
                    )
                    categorical_mask[
                        index, x.numerical.size(-1) : x.size(-1)
                    ] = True
                    if y.categorical.size(-1):
                        targets.append(y.categorical.code.squeeze(-1).long())
                    else:
                        targets.append(y.numerical.squeeze(-1))
                features = TableTensor(numerical=x_pad)
                normalize = Standardize().fit(features[:, :split])
                x_pad = normalize.transform(features).numerical
                target = torch.stack(targets)
                if target.is_floating_point():
                    table = TableTensor(numerical=target.unsqueeze(-1))
                    normalize = Standardize().fit(table[:, :split])
                    target = normalize.transform(table).numerical.squeeze(-1)
                groups.append(
                    SamplingGroup(
                        x=x_pad,
                        y=target,
                        train_size=split,
                        categorical_mask=categorical_mask,
                        num_columns=num_columns,
                    )
                )
            yield groups
