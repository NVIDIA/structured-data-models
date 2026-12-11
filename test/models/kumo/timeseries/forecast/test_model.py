# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import copy
from contextlib import nullcontext
from typing import Any

import pytest
import torch
from torch._dynamo.testing import CompileCounterWithBackend

from sdm import TableTensor
from sdm.models import CompilationConfig, KumoForecast
from sdm.models.kumo.timeseries.forecast import model as kumo_forecast
from sdm.testing import withCUDA


@withCUDA
@pytest.mark.parametrize(
    ("context_size", "horizon"),
    [(1, 120), (37, 600), (511, 120), (512, 120), (513, 600), (1200, 600)],
)
@pytest.mark.parametrize("cross_channel", [False, True])
@pytest.mark.parametrize("alpha", [0.0, 0.5, 1.0])
def test_forward(
    monkeypatch: pytest.MonkeyPatch,
    context_size: int,
    horizon: int,
    cross_channel: bool,
    alpha: float,
    device: torch.device,
) -> None:

    class _KumoForecast(kumo_forecast._KumoForecast):
        def __init__(self, **kwargs: Any) -> None:
            super().__init__(
                channels=32,
                hidden_channels=48,
                num_layers=2,
                num_heads=4,
                cross_channel_heads=4,
                **kwargs,
            )

    monkeypatch.setattr(kumo_forecast, "_KumoForecast", _KumoForecast)
    model = KumoForecast(cross_channel, pretrained=False, device=device)

    # Past and past-and-future covariates:
    x_context = TableTensor.from_tensor(
        torch.randn(context_size, 2, device=device),
        columns=["x1", "x2"],
    )
    x_query = TableTensor.from_tensor(torch.randn(horizon, 0, device=device))

    # Target variates:
    y_context = TableTensor.from_tensor(
        torch.randn(context_size, 3, device=device),
        columns=["y1", "y2", "y3"],
    )

    if context_size < 512:
        with pytest.raises(
            ValueError,
            match="Expected at least 512 context rows",
        ):
            model(x_context, y_context, x_query, alpha=alpha)
        return

    with (
        nullcontext()
        if cross_channel or (alpha < 1 and context_size >= 512 + horizon)
        else pytest.warns(RuntimeWarning, match="Historical covariates")
    ):
        out = model(x_context, y_context, x_query, alpha=alpha)
    assert out.size() == (horizon, 3)
    assert out.device == device
    assert out.numerical.isfinite().all()
    assert "y1" in out.numerical_columns
    assert "y2" in out.numerical_columns
    assert "y3" in out.numerical_columns


@withCUDA
@pytest.mark.parametrize(
    ("num_columns", "horizon"),
    [(1, 24), (3, 49), (13, 49)],
)
def test_missingness(
    monkeypatch: pytest.MonkeyPatch,
    num_columns: int,
    horizon: int,
    device: torch.device,
) -> None:

    class _KumoForecastMissingness(kumo_forecast._KumoForecastMissingness):
        def __init__(self, **kwargs: Any) -> None:
            super().__init__(
                channels=32,
                hidden_channels=48,
                num_layers=2,
                num_heads=4,
                cross_channel_heads=4,
                **kwargs,
            )

    monkeypatch.setattr(
        kumo_forecast,
        "_KumoForecastMissingness",
        _KumoForecastMissingness,
    )
    model = KumoForecast(missingness=True, pretrained=False, device=device)
    data = torch.randn(180, num_columns, device=device)
    data[::3] = torch.nan
    data[70:100, -1] = torch.inf
    if num_columns > 1:
        data[:, 1] = torch.nan
    x, y = data[..., 2:], data[..., :2]
    if num_columns == 3:
        x = TableTensor.from_tensor(x, columns=["HUFL"])
        y = TableTensor.from_tensor(y, columns=["target", "MULL"])

    out = model(x, y, x_query=torch.empty(horizon, 0, device=device))
    assert out.size() == (horizon, min(num_columns, 2))
    assert out.device == device
    assert out.numerical.isfinite().all()
    if num_columns == 3:
        assert tuple(out.numerical_columns) == ("target", "MULL")
    if horizon > 24:
        short = model(x, y, x_query=torch.empty(24, 0, device=device))
        torch.testing.assert_close(out.numerical[:24], short.numerical)


@pytest.mark.usefixtures("compilation")
@pytest.mark.parametrize("variant", ["cross", "independent", "missingness"])
def test_compile_predict(variant: str) -> None:
    counter = CompileCounterWithBackend("eager")
    model = KumoForecast(
        cross_channel=variant != "independent",
        missingness=variant == "missingness",
        pretrained=False,
        device="meta",
        compilation_config=CompilationConfig(
            torch_compile_kwargs={"backend": counter, "fullgraph": True}
        ),
    )
    sizes: dict[str, Any] = {
        "channels": 32,
        "hidden_channels": 48,
        "num_layers": 2,
        "num_heads": 4,
        "cross_channel_heads": 4,
    }
    if variant == "missingness":
        model.model = kumo_forecast._KumoForecastMissingness(**sizes)
    else:
        model.model = kumo_forecast._KumoForecast(
            cross_channel=variant == "cross", **sizes
        )
    # Copies forecast uncompiled.
    reference = copy.deepcopy(model)

    # Forecasts with other variates, contexts, horizons, estimator batches
    # and numbers of DARR windows share one graph, also when sizes are equal
    # in the first one, here 2 windows and 2 variates. A single window (one
    # estimator per batch) and a single variate compile once more each. The
    # last forecast encodes more DARR windows than one kernel call of
    # attention takes, in chunks.
    forecasts = (
        # (rows, targets, covariates, horizon, estimators, batch, alpha)
        (600, 1, 1, 72, 2, 2, 1.0),
        (800, 1, 0, 200, 4, 2, 1.0),
        (1500, 2, 1, 100, 2, 2, 0.5),
        (1200, 3, 0, 150, 1, 1, 0.0),
        (520, 5, 4, 24, 3, 3, 1.0),
        (40_000, 2, 0, 24, 2, 2, 0.5),
    )
    for (
        rows,
        targets,
        covariates,
        horizon,
        estimators,
        batch,
        alpha,
    ) in forecasts:
        if variant == "missingness" and alpha < 1:
            continue
        data = torch.randn(rows, targets + covariates).cumsum(0)
        data[::7, 0] = torch.nan
        x = TableTensor.from_tensor(data[:, targets:])
        y = TableTensor.from_tensor(data[:, :targets])
        query = torch.empty(horizon, 0)
        kwargs: dict[str, Any] = {
            "num_estimators": estimators,
            "estimator_batch_size": batch,
            "alpha": alpha,
            "batch_size": 1024,
        }
        torch.testing.assert_close(
            actual=model(x, y, query, **kwargs).numerical,
            expected=reference(x, y, query, **kwargs).numerical,
            atol=1e-4,
            rtol=1e-4,
        )
    assert reference._compiled_models is None
    # Missingness runs a single variate as the 7 variates it was trained on,
    # and has no DARR, so it never sees a single variate or window.
    assert counter.frame_count == (1 if variant == "missingness" else 3)
    # Compiled code runs attention itself.
    for graph in counter.graphs:
        assert all("sdm.sdpa" not in str(n.target) for n in graph.graph.nodes)
