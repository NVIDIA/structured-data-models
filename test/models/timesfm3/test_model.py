# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import copy

import pytest
import torch
from torch._dynamo.testing import CompileCounter

from sdm import TableTensor
from sdm.models import CompilationConfig, TimesFM3
from sdm.models.timesfm3.model import _TimesFM3


def test_forward() -> None:
    model = TimesFM3(pretrained=False)

    # Past and past-and-future covariates:
    x_context = TableTensor.from_tensor(
        torch.randn(5, 4),
        columns=["x1", "x2", "x3", "x4"],
    )
    x_query = TableTensor.from_tensor(
        torch.randn(3, 2),
        columns=["x2", "x4"],
    )

    # Target variates:
    y_context = TableTensor.from_tensor(
        torch.randn(5, 3),
        columns=["y1", "y2", "y3"],
    )

    out = model(x_context, y_context, x_query)
    assert out.size() == (3, 3 * 9)
    assert out.numerical.isfinite().all()
    assert "y1__q10" in out.numerical_columns
    assert "y2__q50" in out.numerical_columns
    assert "y3__q90" in out.numerical_columns

    model.fit(
        x=x_context,
        y=y_context,
        context_only_columns=["x1", "x3"],
    )
    torch.testing.assert_close(model.predict(x_query).numerical, out.numerical)


@pytest.mark.usefixtures("compilation")
def test_compile_predict() -> None:
    counter = CompileCounter()
    model = TimesFM3(
        pretrained=False,
        device="meta",
        compilation_config=CompilationConfig(
            torch_compile_kwargs={"backend": counter, "fullgraph": True}
        ),
    )
    model.model = _TimesFM3(channels=32, num_layers=2, num_heads=2)
    for parameter in model.parameters():
        torch.nn.init.normal_(parameter, std=0.02)

    # Fits with other series, rows, columns, horizons and estimator batches
    # share one graph, with one more each for a batch of one with a single
    # variate, for leading missing values, which mask patches, and for those
    # of a single variate. A query without rows skips the model.
    fits = (
        # (series, rows, horizon, covariates, context only, targets,
        #  estimator batch size, leading missing values)
        ((), 100, 40, 2, 1, 2, 2, 0),
        ((), 1, 1, 0, 0, 1, 1, 0),
        ((3,), 300, 130, 1, 2, 3, 2, 0),
        ((2,), 70, 5, 3, 0, 1, 4, 40),
        ((2,), 90, 20, 0, 0, 1, 2, 30),
        ((4,), 200, 60, 0, 0, 1, 3, 70),
        ((), 20, 0, 0, 0, 1, 2, 0),
    )
    for series, rows, horizon, *columns, batch, missing in fits:
        num_x, num_only, num_y = columns
        names = [f"x{j}" for j in range(num_x + num_only)]
        x = TableTensor.from_tensor(
            torch.randn(*series, rows + horizon, len(names)).cumsum(-2),
            columns=names,
        )
        y = torch.randn(*series, rows, num_y).cumsum(-2)
        y[..., :missing, :] = torch.nan
        model.fit(
            x=x[..., :rows, :],
            y=TableTensor.from_tensor(y),
            context_only_columns=names[num_x:],
            num_estimators=4,
            estimator_batch_size=batch,
        )
        # Copies predict uncompiled.
        reference = copy.deepcopy(model)
        x_query = x[..., rows:, :].select_columns(names[:num_x])
        torch.testing.assert_close(
            actual=model.predict(x_query).numerical,
            expected=reference.predict(x_query).numerical,
            atol=1e-4,
            rtol=1e-4,
        )
        assert reference._compiled_models is None
    assert counter.frame_count == 4
