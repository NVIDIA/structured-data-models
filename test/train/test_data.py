# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Iterable

import pytest
import torch

from sdm import CategoricalTensor, TableTensor
from sdm.prior import Prior
from train.data import sample_batch


class SequencePrior(Prior):
    def __init__(
        self, samples: Iterable[tuple[TableTensor, TableTensor] | None]
    ) -> None:
        self.samples = iter(samples)

    def sample(
        self,
        num_rows: int,
        *,
        generator: torch.Generator | None = None,
        device: torch.device | str | None = None,
    ) -> tuple[TableTensor, TableTensor] | None:
        return next(self.samples)


def categorical_target(labels: list[int]) -> TableTensor:
    return TableTensor(
        categorical=CategoricalTensor(
            code=torch.tensor(labels).unsqueeze(-1),
            categories=(torch.tensor([10, 20, 30]),),
        ),
    )


def test_classification_retries_and_preserves_split() -> None:
    x = TableTensor.from_tensor(torch.arange(8).float().view(4, 2))
    y = categorical_target([0, 1, 1, 0])
    prior = SequencePrior(
        [
            None,
            (x, categorical_target([0, 0, 0, 0])),
            (x, categorical_target([0, 1, 2, 0])),
            (x, categorical_target([0, 1, -1, 0])),
            (x, y),
        ]
    )
    batch = sample_batch(prior, context_size=2, query_size=2)

    torch.testing.assert_close(batch.x_context.numerical, x[:2].numerical)
    torch.testing.assert_close(batch.x_query.numerical, x[2:].numerical)
    torch.testing.assert_close(
        batch.y_context.categorical.code, y[:2].categorical.code
    )
    torch.testing.assert_close(
        batch.y_query.categorical.code, y[2:].categorical.code
    )
    torch.testing.assert_close(
        batch.y_query.categorical.categories[0], torch.tensor([10, 20, 30])
    )


def test_regression_split_and_device_transfer() -> None:
    x = TableTensor.from_tensor(torch.arange(10).float().view(5, 2))
    y = TableTensor.from_tensor(torch.arange(5).float().view(5, 1))
    batch = sample_batch(
        SequencePrior([(x, y)]), context_size=3, query_size=2
    ).to("cpu")

    for actual, expected in zip(
        batch, (x[:3], y[:3], x[3:], y[3:]), strict=True
    ):
        torch.testing.assert_close(actual.numerical, expected.numerical)
        assert actual.columns == expected.columns


def test_rejection_is_bounded() -> None:
    prior = SequencePrior([None, None])
    with pytest.raises(RuntimeError, match="No valid task after 2 attempts"):
        sample_batch(prior, context_size=2, query_size=2, max_attempts=2)


def test_prior_errors_propagate() -> None:
    def broken_samples() -> Iterable[tuple[TableTensor, TableTensor]]:
        raise ValueError("Broken prior")
        yield  # pragma: no cover

    with pytest.raises(ValueError, match="Broken prior"):
        sample_batch(
            SequencePrior(broken_samples()), context_size=2, query_size=2
        )
