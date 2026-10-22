# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import subprocess
import sys
from collections.abc import Iterator
from itertools import islice
from typing import Literal

import pytest
import torch
from torch.utils.data import DataLoader
from train.kumo.tabular.loader import PriorDataset, SamplingGroup

from sdm.prior import RandomPrior


class _FinitePriorDataset(PriorDataset):
    def __iter__(self) -> Iterator[list[SamplingGroup]]:
        yield from islice(super().__iter__(), 2)


def _batches(
    task: Literal["classification", "regression"],
    workers: int,
    rank: int = 0,
) -> list[list[SamplingGroup]]:
    return list(
        DataLoader(
            _FinitePriorDataset(
                prior=RandomPrior(
                    task=task, num_numerical=2, num_categorical=1
                ),
                batch_size=4,
                group_size=2,
                min_rows=16,
                max_rows=32,
                min_train_size=0.3,
                max_train_size=0.9,
                replay_small=False,
                seed=42,
                rank=rank,
                world_size=2,
            ),
            batch_size=None,
            num_workers=workers,
            multiprocessing_context="spawn" if workers else None,
        )
    )


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_worker_matches_inline_sampling(
    task: Literal["classification", "regression"],
) -> None:
    inline = _batches(task=task, workers=0)
    prefetched = _batches(task=task, workers=1)
    for left_batch, right_batch in zip(inline, prefetched, strict=True):
        assert sum(group.x.size(0) for group in right_batch) == 4
        assert len({group.x.size(1) for group in right_batch}) == 1
        for left, right in zip(left_batch, right_batch, strict=True):
            assert left.train_size == right.train_size
            for field in ("x", "y", "categorical_mask", "num_columns"):
                actual = getattr(right, field)
                assert actual.device.type == "cpu"
                torch.testing.assert_close(
                    actual, getattr(left, field), rtol=0, atol=0
                )


def test_workers_preserve_rank_layout_without_repeating_contents() -> None:
    first = _batches(task="classification", workers=2, rank=0)
    second = _batches(task="classification", workers=2, rank=1)
    assert len(first) == len(second) == 4
    for left_batch, right_batch in zip(first, second, strict=True):
        for left, right in zip(left_batch, right_batch, strict=True):
            assert left.x.shape == right.x.shape
            assert left.train_size == right.train_size
            assert not torch.equal(left.x, right.x)


def test_training_import_does_not_start_training() -> None:
    subprocess.run(
        [sys.executable, "-c", "import train.kumo.tabular.train"],
        check=True,
        capture_output=True,
    )
