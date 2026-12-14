# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import functools
from typing import Literal

import pytest
import torch

from sdm import CategoricalTensor, TableTensor
from sdm.models import TabFM
from sdm.models.tabfm import model as tabfm_module
from sdm.testing import onlyCUDA, withCUDA


@withCUDA
@pytest.mark.parametrize("dtype", [torch.int64, torch.float32])
@pytest.mark.parametrize("estimator_batch_size", [1, 2, None])
def test_forward(
    device: torch.device,
    dtype: torch.dtype,
    estimator_batch_size: int | None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        tabfm_module,
        "_TabFM",
        functools.partial(
            tabfm_module._TabFM,
            channels=64,
            num_inducing_points=128,
            num_readout_tokens=4,
            num_icl_layers=4,
        ),
    )

    model = TabFM(
        task="regression" if dtype.is_floating_point else "classification",
        pretrained=False,
        device=device,
    )
    # Make predictions sensitive to cached attention and feature permutations.
    for parameter in model.parameters():
        if not parameter.any():
            torch.nn.init.normal_(parameter, std=0.02)
    if device.type == "cpu":
        assert repr(model) == "TabFM()"
    else:
        assert repr(model) == "TabFM(device=cuda:0)"

    x = TableTensor(
        numerical=torch.randn(8, 3, device=device),
        categorical=CategoricalTensor.from_tensor(
            torch.randint(0, 2, (8, 3), device=device)
        ),
    )
    x_context, x_query = x.split(5, dim=0)

    if dtype.is_floating_point:
        y_context = torch.randn(5, 1, device=device)
    else:
        y_context = torch.tensor([0, 1, 0, 1, 0], device=device).unsqueeze(-1)

    generator = torch.Generator(device=device).manual_seed(1)
    out = model(
        x_context=x_context,
        y_context=y_context,
        x_query=x_query,
        num_estimators=9,
        generator=generator,
    )
    assert out.dtype == x_context.dtype
    assert out.device == device
    assert torch.is_inference(out)
    if dtype.is_floating_point:
        assert out.size() == (3, 1)
    else:
        assert out.size() == (3, 2)

    generator = torch.Generator(device=device).manual_seed(1)
    batched = model(
        x_context=x_context,
        y_context=y_context,
        x_query=x_query,
        num_estimators=9,
        estimator_batch_size=estimator_batch_size,
        generator=generator,
    )
    assert batched.allclose(out, atol=1e-4, rtol=1e-4)

    generator = torch.Generator(device=device).manual_seed(1)
    model.fit(
        x=x_context,
        y=y_context,
        num_estimators=9,
        estimator_batch_size=estimator_batch_size,
        generator=generator,
    )
    assert model._cache is not None
    assert model._cache.size() > 0
    assert model.predict(x_query).allclose(out, atol=1e-4, rtol=1e-4)
    model.clear()


@onlyCUDA
@pytest.mark.parametrize("num_classes", [0, 3])
def test_offload(num_classes: int, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SDM_OFFLOAD_ROWS_PER_CHUNK", "6")
    device = torch.device("cuda", torch.cuda.current_device())
    model = TabFM(
        task="classification" if num_classes else "regression",
        pretrained=False,
        device=device,
    )
    for parameter in model.parameters():
        if not parameter.any():
            torch.nn.init.normal_(parameter, std=0.02)

    x = TableTensor(
        numerical=torch.randn(31, 3, device=device),
        categorical=CategoricalTensor.from_tensor(
            torch.randint(2, (31, 2), device=device)
        ),
    )
    x_context, x_query = x.split(24, dim=0)
    y_context = torch.randn(24, 1, device=device)
    if num_classes:
        y_context = (
            torch.arange(24, device=device)
            .remainder(num_classes)
            .unsqueeze(-1)
        )

    def run(offload: Literal["cpu"] | None) -> list[torch.Tensor]:
        model.fit(
            x_context,
            y_context,
            generator=torch.Generator(device=device).manual_seed(0),
            offload=offload,
            num_estimators=3,
            estimator_batch_size=2,
        )
        predicted = model.predict(x_query)
        out = model(
            x_context,
            y_context,
            x_query,
            generator=torch.Generator(device=device).manual_seed(0),
            offload=offload,
            num_estimators=3,
            estimator_batch_size=2,
        )
        return [predicted.numerical, out.numerical]

    for actual, expected in zip(run("cpu"), run(None), strict=True):
        torch.testing.assert_close(
            actual=actual,
            expected=expected,
            atol=1e-4,
            rtol=1e-4,
        )
