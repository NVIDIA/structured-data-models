# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from sdm import Stype, Task
from sdm.prior import RandomPrior


@pytest.mark.parametrize("task", list(Task))
@pytest.mark.parametrize("counts", [(2, 2), (3, 0), (0, 3)])
def test_sample(task: Task, counts: tuple[int, int]) -> None:
    num_numerical, num_categorical = counts
    prior = RandomPrior(
        task=task,
        num_numerical=num_numerical,
        num_categorical=num_categorical,
        cardinality=4,
        num_classes=3,
    )
    x, y = prior.sample(32)

    assert x.shape == (32, sum(counts))
    assert x.numerical.shape == (32, num_numerical)
    assert x.categorical.shape == (32, num_categorical)
    assert torch.isfinite(x.numerical).all()
    assert not x.numerical.requires_grad
    assert not x.numerical.is_inference()
    assert (x.categorical.code >= 0).all()
    assert (x.categorical.code < 4).all()
    for categories in x.categorical.categories:
        torch.testing.assert_close(categories, torch.arange(4))
    assert y.shape == (32, 1)
    assert y.active_stypes == {task.stype}
    assert y.columns[task.stype] == ("target",)
    if task == Task.classification:
        torch.testing.assert_close(
            y.categorical.categories[0], torch.arange(3)
        )
        assert (y.categorical.code >= 0).all()
        assert (y.categorical.code < 3).all()
    else:
        assert y.active_stypes == {Stype.numerical}
        assert torch.isfinite(y.numerical).all()


@pytest.mark.parametrize("task", list(Task))
def test_generator_reproduces_sample(task: Task) -> None:
    prior = RandomPrior(task=task)
    state = torch.random.get_rng_state()
    first = prior.sample(32, generator=torch.Generator().manual_seed(13))
    repeated = prior.sample(32, generator=torch.Generator().manual_seed(13))

    assert torch.equal(torch.random.get_rng_state(), state)
    for actual, expected in zip(first, repeated, strict=True):
        torch.testing.assert_close(actual.numerical, expected.numerical)
        torch.testing.assert_close(
            actual.categorical.code, expected.categorical.code
        )
        assert actual.columns == expected.columns
