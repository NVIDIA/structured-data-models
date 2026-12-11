# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from sdm import TableTensor
from sdm.models.chronos3 import Chronos3


@pytest.mark.parametrize("cross_learning", [False, True])
def test_forward(cross_learning: bool) -> None:
    model = Chronos3(pretrained=False)

    # Past and past-and-future covariates:
    x_context = TableTensor.from_tensor(
        torch.randn(2, 40, 4),
        columns=["x1", "x2", "x3", "x4"],
    )
    x_query = TableTensor.from_tensor(
        torch.randn(2, 3, 2),
        columns=["x2", "x4"],
    )

    # Target variates with missing values:
    y = torch.randn(2, 40, 3)
    y[0, :10, 0] = torch.nan
    y_context = TableTensor.from_tensor(y, columns=["y1", "y2", "y3"])

    out = model(
        x_context=x_context,
        y_context=y_context,
        x_query=x_query,
        num_estimators=1,
        cross_learning=cross_learning,
    )
    assert out.size() == (2, 3, 3 * 103)
    assert out.numerical.isfinite().all()
    for column in ("y1__q0.1", "y1__q01", "y2__q50", "y3__q99", "y3__q99.9"):
        assert column in out.numerical_columns

    model.fit(
        x=x_context,
        y=y_context,
        context_only_columns=["x1", "x3"],
        num_estimators=1,
        cross_learning=cross_learning,
    )
    torch.testing.assert_close(model.predict(x_query).numerical, out.numerical)


def test_unobserved_target() -> None:
    model = Chronos3(pretrained=False)
    y = torch.randn(1, 32, 2)
    y[:, :, 1] = torch.nan
    out = model(
        x_context=torch.empty(1, 32, 0),
        y_context=y,
        x_query=torch.empty(1, 5, 0),
        num_estimators=1,
    )
    assert (out.numerical[..., 103:] == 0).all()


def test_long_horizon() -> None:
    model = Chronos3(pretrained=False)
    out = model(
        x_context=torch.empty(1, 32, 0),
        y_context=torch.randn(1, 32, 1),
        x_query=torch.empty(1, 1025, 0),
        num_estimators=1,
    )
    assert out.size() == (1, 1025, 103)
    assert out.numerical.isfinite().all()
