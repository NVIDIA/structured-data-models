# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
from torch import Tensor

from sdm.prior import CorrelatedContext
from sdm.prior.tabular.activation import (
    CallableActivation,
    StandardizedActivation,
)
from sdm.prior.tabular.functions import (
    ConcatParentMerger,
    MixtureFunction,
    RandomDiscretization,
    RandomFunction,
    RandomLinear,
    RandomNN,
    RandomQuadratic,
)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize(
    "fn",
    [
        RandomLinear(),
        RandomQuadratic(max_channels=3),
        RandomNN(
            num_layers=1,
            hidden_channels=7,
            activation=StandardizedActivation(
                CallableActivation(Tensor.tanh), scale=2.0
            ),
        ),
        RandomNN(
            num_layers=3,
            hidden_channels=7,
            activation=StandardizedActivation(
                CallableActivation(Tensor.tanh), scale=2.0
            ),
        ),
        RandomDiscretization(num_centers=3, p=1.5),
        RandomDiscretization(num_centers=100, p=2.0),
        MixtureFunction(
            fns=[RandomLinear(), RandomQuadratic()],
            key="function_type",
        ),
    ],
    ids=[
        "linear",
        "quadratic",
        "nn-one",
        "nn-three",
        "discrete",
        "capped",
        "mixture",
    ],
)
def test_function_shape_dtype_and_replay(
    fn: RandomFunction, dtype: torch.dtype
) -> None:
    x = torch.randn(13, 5, dtype=dtype)
    generator = torch.Generator()
    state = generator.get_state()
    with CorrelatedContext(generator=generator):
        actual = fn.forward(x=x, out_channels=3, generator=generator)
    generator.set_state(state)
    with CorrelatedContext(generator=generator):
        repeated = fn.forward(x=x, out_channels=3, generator=generator)

    assert actual.shape == (13, 3)
    assert actual.dtype == dtype
    assert actual.isfinite().all()
    torch.testing.assert_close(actual, repeated, rtol=0, atol=0)


def test_discretization_limits_distinct_outputs() -> None:
    fn = RandomDiscretization(num_centers=3, p=2.0)
    actual = fn.forward(x=torch.randn(17, 5), out_channels=4)
    assert actual.unique(dim=0).size(0) <= 3


def test_concat_parent_values() -> None:
    parent_values = [torch.randn(13, 2), torch.randn(13, 5)]
    random_fn = RandomLinear()
    generator = torch.Generator()
    state = generator.get_state()
    actual = ConcatParentMerger().forward(
        parent_values=parent_values,
        random_fn=random_fn,
        out_channels=4,
        generator=generator,
    )
    generator.set_state(state)
    expected = random_fn.forward(
        x=torch.cat(parent_values, dim=-1),
        out_channels=4,
        generator=generator,
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
