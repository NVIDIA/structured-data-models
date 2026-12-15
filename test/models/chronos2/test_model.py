# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import copy

import pytest
import torch
from torch._dynamo.testing import CompileCounter

from sdm import TableTensor
from sdm.models import Chronos2, CompilationConfig
from sdm.models.chronos2.model import _Chronos2


@pytest.mark.parametrize("cross_learning", [False, True])
def test_forward(cross_learning: bool) -> None:
    model = Chronos2(pretrained=False)

    # Past and past-and-future covariates:
    x_context = TableTensor.from_tensor(
        torch.randn(2, 5, 4),
        columns=["x1", "x2", "x3", "x4"],
    )
    x_query = TableTensor.from_tensor(
        torch.randn(2, 3, 2),
        columns=["x2", "x4"],
    )

    # Target variates:
    y_context = TableTensor.from_tensor(
        torch.randn(2, 5, 3),
        columns=["y1", "y2", "y3"],
    )

    out = model(
        x_context=x_context,
        y_context=y_context,
        x_query=x_query,
        num_estimators=1,
        cross_learning=cross_learning,
    )
    assert out.size() == (2, 3, 3 * 21)
    assert out.numerical.isfinite().all()
    assert "y1__q01" in out.numerical_columns
    assert "y2__q05" in out.numerical_columns
    assert "y1__q10" in out.numerical_columns
    assert "y2__q50" in out.numerical_columns
    assert "y3__q90" in out.numerical_columns
    assert "y3__q99" in out.numerical_columns

    model.fit(
        x=x_context,
        y=y_context,
        num_estimators=1,
        context_only_columns=["x1", "x3"],
        cross_learning=cross_learning,
    )
    torch.testing.assert_close(model.predict(x_query).numerical, out.numerical)


@pytest.mark.usefixtures("compilation")
def test_compile_predict() -> None:
    torch.manual_seed(0)
    counter = CompileCounter()
    model = Chronos2(
        pretrained=False,
        device="meta",
        compilation_config=CompilationConfig(
            torch_compile_kwargs={"backend": counter, "fullgraph": True}
        ),
    )
    model.model = _Chronos2(
        channels=32,
        hidden_channels=64,
        num_layers=1,
        num_heads=2,
        max_output_patches=2,
    )

    # Fits with other series, variates and context steps, missing values,
    # cross learning, and horizons shorter than a patch or with a rollout
    # share one graph, also when sizes are equal in the first fit, here 3
    # series and 3 variates. A single variate compiles another one, and so
    # does a single series of several variates, as in cross learning.
    fits = (
        # (series, rows, horizon, targets, covariates, cross learning)
        (3, 50, 20, 2, 1, False),
        (2, 20, 5, 1, 0, False),
        (1, 1, 1, 1, 2, False),
        (4, 40, 70, 2, 0, False),
        (3, 30, 17, 1, 1, True),
        (1, 20, 40, 1, 0, False),
    )
    for series, rows, horizon, targets, covariates, cross in fits:
        x = TableTensor.from_tensor(
            torch.randn(series, rows + horizon, covariates).cumsum(-2)
        )
        y = torch.randn(series, rows, targets).cumsum(-2)
        y[0, : rows // 2, 0] = torch.nan
        model.fit(
            x[..., :rows, :],
            TableTensor.from_tensor(y),
            num_estimators=1,
            cross_learning=cross,
        )
        # Copies predict uncompiled.
        reference = copy.deepcopy(model)
        x_query = x[..., rows:, :]
        torch.testing.assert_close(
            actual=model.predict(x_query).numerical,
            expected=reference.predict(x_query).numerical,
            atol=1e-4,
            rtol=1e-4,
        )
        assert reference._compiled_models is None
    assert counter.frame_count == 3
