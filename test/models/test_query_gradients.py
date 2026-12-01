# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Callable
from typing import Literal

import pytest
import torch
from torch import Tensor

import sdm.processing as sp
from sdm.models import ICLModel, KumoTabular, TabICLv2
from sdm.testing import withCUDA

Task = Literal["classification", "regression"]


def _tabiclv2(task: Task, device: torch.device | None = None) -> ICLModel:
    return TabICLv2(task=task, pretrained=False, device=device)


def _kumo_tabular(task: Task, device: torch.device | None = None) -> ICLModel:
    return KumoTabular(
        task=task,
        size="small",
        pretrained=False,
        device=device,
    )


@pytest.fixture(
    params=[
        pytest.param(_tabiclv2, id="tabiclv2"),
        pytest.param(_kumo_tabular, id="kumo_tabular"),
    ]
)
def build(
    request: pytest.FixtureRequest,
) -> Callable[[Task, torch.device | None], ICLModel]:
    def randomized(task: Task, device: torch.device | None = None) -> ICLModel:
        model = request.param(task, device).requires_grad_(False)
        # Residual branches are zero-initialized, so an untrained model
        # ignores the query features.
        for parameter in model.parameters():
            if not parameter.any():
                torch.nn.init.normal_(parameter, std=0.02)
        return model

    return randomized


def _data(
    task: Task,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> tuple[Tensor, Tensor, Tensor]:
    x_context = torch.randn(256, 8, device=device, dtype=dtype)
    if task == "regression":
        y_context = x_context[:, :1].sin() + x_context[:, 1:2]
    else:
        y_context = (x_context[:, :1] > 0).long()
    return x_context, y_context, torch.randn(6, 8, device=device, dtype=dtype)


def _weight(out: Tensor, task: Task) -> Tensor:
    # Weight rows only for regression, where quantiles are sorted, and
    # classes for classification, whose probabilities sum to one.
    return torch.randn(
        out.size(-2),
        1 if task == "regression" else out.size(-1),
        device=out.device,
        dtype=out.dtype,
    )


@withCUDA
@pytest.mark.parametrize("task", ["classification", "regression"])
def test_predict_gradients_match_forward(
    build: Callable[[Task, torch.device | None], ICLModel],
    task: Task,
    device: torch.device,
) -> None:
    model = build(task, device)
    x_context, y_context, x_query = _data(task, device)
    # Trimming selects estimators by value, so near ties can route cached and
    # uncached gradients through different estimators.
    recipe = model.default_recipe()
    recipe.output = [
        sp.TaskDispatch(regression=sp.SortQuantiles()),
        sp.AverageEstimators(),
        sp.TaskDispatch(classification=sp.Softmax()),
    ]
    # Each `Choice` option serves more than one estimator.
    num_estimators = 8
    model.fit(
        x=x_context,
        y=y_context,
        recipe=recipe,
        num_estimators=num_estimators,
        generator=torch.Generator(device).manual_seed(0),
    )
    expected = model.predict(x_query)
    assert torch.is_inference(expected)

    query = x_query.clone().requires_grad_()
    out = model.predict(query)
    torch.testing.assert_close(
        actual=out.numerical,
        expected=expected.numerical,
        atol=1e-4,
        rtol=1e-4,
    )
    weight = _weight(out.numerical, task)
    (grad,) = torch.autograd.grad((out.numerical * weight).sum(), query)
    assert grad.isfinite().all()
    assert grad.count_nonzero() > 0

    # The uncached forward recomputes the context with the same estimators.
    query = x_query.clone().requires_grad_()
    out = model(
        x_context=x_context,
        y_context=y_context,
        x_query=query,
        recipe=recipe,
        num_estimators=num_estimators,
        generator=torch.Generator(device).manual_seed(0),
    )
    (expected_grad,) = torch.autograd.grad(
        outputs=(out.numerical * weight).sum(),
        inputs=query,
    )
    torch.testing.assert_close(grad, expected_grad, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_predict_gradients_match_finite_differences(
    build: Callable[[Task, torch.device | None], ICLModel],
    task: Task,
) -> None:
    model = build(task, None).to(torch.float64)
    x_context, y_context, query = _data(task, dtype=torch.float64)
    # Four estimators use each `Choice` option of `KumoTabular` once and keep
    # its trimmed regression average from discarding any of them.
    model.fit(
        x=x_context,
        y=y_context,
        recipe=model.default_recipe().append_features(sp.Cast(torch.float64)),
        num_estimators=4,
    )

    query.requires_grad_()
    out = model.predict(query).numerical
    weight = _weight(out, task)
    (grad,) = torch.autograd.grad((out * weight).sum(), query)

    # Rows are predicted independently, so one batch steps each query cell.
    eps = 3e-4
    R, C = query.size()
    steps = eps * torch.eye(C, dtype=query.dtype)  # [C, C]
    steps = torch.stack((steps, -steps)).unsqueeze(1)  # [2, 1, C, C]
    out = model.predict((query.detach()[:, None] + steps).flatten(end_dim=-2))
    out = out.numerical.unflatten(0, (2, R, C))  # [2, R, C, Y]
    finite_difference = ((out[0] - out[1]) * weight[:, None]).sum(-1)
    finite_difference /= 2 * eps  # [R, C]

    # Network Fourier features are single precision, and cells within a step
    # of a kink, such as a `RankGaussian` knot, mismatch.
    error = (finite_difference - grad).abs() / grad.abs().clamp_min(1e-12)
    assert error.median() < 2e-2


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_predict_gradients_are_zero_beyond_bounds_and_at_missing_values(
    build: Callable[[Task, torch.device | None], ICLModel],
    task: Task,
) -> None:
    model = build(task, None)
    x_context, y_context, query = _data(task)
    model.fit(x_context, y_context, num_estimators=4)

    # Beyond the clipping bound at 100 context standard deviations.
    query[:, 0] = 1e4
    query[::2, 1] = torch.nan
    query.requires_grad_()
    out = model.predict(query).numerical
    (grad,) = torch.autograd.grad((out * _weight(out, task)).sum(), query)

    assert grad.isfinite().all()
    assert (grad[:, 0] == 0).all()
    assert (grad[::2, 1] == 0).all()
    assert grad[1::2, 1].count_nonzero() > 0
