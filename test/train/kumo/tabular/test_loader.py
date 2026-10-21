# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
from torch.utils.data import DataLoader
from train.kumo.tabular.loader import PriorDataset

from sdm import TableTensor
from sdm.prior import Prior, RandomPrior
from sdm.testing import withCUDA


@pytest.mark.parametrize("task", ["classification", "regression"])
@withCUDA
def test_prior_loader_preserves_tables(
    task: str, device: torch.device
) -> None:
    prior = RandomPrior(task=task)
    x, y = prior.sample(num_rows=12, device=device)

    class RejectThenSample(Prior):
        rejected = False

        def sample(self, num_rows, *, generator=None, device=None):
            if not self.rejected:
                self.rejected = True
                return None
            return x, y

    batches = iter(
        DataLoader(
            PriorDataset(
                prior=RejectThenSample(),
                num_rows=12,
                train_size=8,
                device=device,
            ),
            batch_size=None,
            num_workers=0,
        )
    )
    for _ in range(2):
        features, targets, train_size = next(batches)
        assert features is x
        assert targets is y
        assert train_size == 8
        assert features[:train_size].shape == (8, 4)
        assert targets[train_size:].shape == (4, 1)


@pytest.mark.parametrize("task", ["classification", "regression"])
@withCUDA
def test_prior_loader_reproducibility(task: str, device: torch.device) -> None:
    def stream():
        return iter(
            DataLoader(
                PriorDataset(
                    prior=RandomPrior(task=task),
                    num_rows=12,
                    train_size=8,
                    generator=torch.Generator(device=device).manual_seed(42),
                    device=device,
                ),
                batch_size=None,
                num_workers=0,
            )
        )

    first, repeated = stream(), stream()
    previous = None
    for _ in range(2):
        x, y, _ = next(first)
        repeated_x, repeated_y, _ = next(repeated)
        assert isinstance(x, TableTensor)
        torch.testing.assert_close(
            x.numerical,
            repeated_x.numerical,
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            x.categorical.code,
            repeated_x.categorical.code,
            rtol=0,
            atol=0,
        )
        if task == "classification":
            torch.testing.assert_close(
                y.categorical.code,
                repeated_y.categorical.code,
                rtol=0,
                atol=0,
            )
        else:
            torch.testing.assert_close(
                y.numerical,
                repeated_y.numerical,
                rtol=0,
                atol=0,
            )
        if previous is not None:
            assert not torch.equal(x.numerical, previous.numerical)
        previous = x
