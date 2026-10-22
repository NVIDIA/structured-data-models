# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from typing import NamedTuple

import numpy as np
import torch

from sdm import Stype, TableTensor
from sdm.prior import Prior
from sdm.processing import Standardize


class SamplingGroup(NamedTuple):
    x: torch.Tensor  # [B, R, padded_columns]
    y: torch.Tensor  # [B, R]
    train_size: int
    categorical_mask: torch.Tensor  # [B, padded_columns]
    num_columns: torch.Tensor  # [B]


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
    """Sample and pad one group, fitting normalization on context rows only."""
    fraction = rng.uniform(low=min_train_size, high=max_train_size)
    split = min(max(int(num_rows * fraction), 1), num_rows - 1)
    samples = []
    # The prior may reject samples; retry until the group is full.
    while len(samples) < group_size:
        sample = prior.sample(
            num_rows=num_rows,
            generator=generator,
            device=device,
        )
        if sample is not None:
            samples.append(sample)
    width = max(x.size(-1) for x, _ in samples)
    x_pad = samples[0][0].numerical.new_zeros(group_size, num_rows, width)
    categorical_mask = torch.zeros(
        group_size, width, dtype=torch.bool, device=x_pad.device
    )
    num_columns = torch.tensor(
        [x.size(-1) for x, _ in samples], device=x_pad.device
    )
    targets = []
    for index, (x, y) in enumerate(samples):
        if not x.active_stypes <= {Stype.numerical, Stype.categorical}:
            raise ValueError(
                "Training features must be numerical or categorical"
            )
        categorical = x.categorical.code.to(x.numerical.dtype).masked_fill(
            x.categorical.code < 0, torch.nan
        )
        x_pad[index, :, : x.size(-1)] = torch.cat(
            (x.numerical, categorical), dim=-1
        )
        categorical_mask[index, x.numerical.size(-1) : x.size(-1)] = True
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
    return SamplingGroup(
        x=x_pad,
        y=target,
        train_size=split,
        categorical_mask=categorical_mask,
        num_columns=num_columns,
    )
