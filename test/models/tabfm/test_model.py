# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import copy
import functools
from typing import Literal

import pytest
import torch
from torch._dynamo.testing import CompileCounter

from sdm import CategoricalTensor, TableTensor
from sdm.models import CompilationConfig, TabFM
from sdm.models.tabfm import model as tabfm_module
from sdm.testing import withCUDA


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


@pytest.mark.usefixtures("compilation")
@pytest.mark.parametrize("task", ["classification", "regression"])
def test_compile_predict(
    task: Literal["classification", "regression"],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        tabfm_module,
        "_TabFM",
        functools.partial(
            tabfm_module._TabFM,
            channels=32,
            num_embedding_layers=1,
            num_inducing_points=8,
            num_readout_tokens=2,
            num_icl_layers=2,
        ),
    )
    counter = CompileCounter()
    model = TabFM(
        task=task,
        pretrained=False,
        compilation_config=CompilationConfig(
            torch_compile_kwargs={"backend": counter, "fullgraph": True}
        ),
    )
    for parameter in model.parameters():
        if not parameter.any():
            torch.nn.init.normal_(parameter, std=0.02)

    # Fits with other rows, columns, estimator batches and classes, and
    # queries of any number of rows, share one graph.
    fits = (
        # (rows, columns, estimator batch size, classes, query rows)
        (48, 4, 2, 3, 2),
        (60, 9, 6, 10, 8),
    )
    for rows, columns, estimator_batch_size, classes, query in fits:
        code = torch.arange(rows).remainder(classes).unsqueeze(-1)
        x = TableTensor(
            numerical=torch.randn(rows, columns),
            categorical=CategoricalTensor.from_tensor(code),
        )
        context = rows - query
        y = torch.randn(context, 1)
        if task == "classification":
            y = code[:context]
        model.fit(
            x[:context],
            y,
            num_estimators=6,
            estimator_batch_size=estimator_batch_size,
        )
        # Copies predict uncompiled.
        reference = copy.deepcopy(model)
        for x_query in (x[context:], x[context : context + 1], x[:0]):
            torch.testing.assert_close(
                actual=model.predict(x_query).numerical,
                expected=reference.predict(x_query).numerical,
                atol=1e-4,
                rtol=1e-4,
            )
        assert reference._compiled_models is None
    assert counter.frame_count == 1


@pytest.mark.parametrize("num_classes", [0, 3])
def test_offload(num_classes: int, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SDM_OFFLOAD_ROWS_PER_CHUNK", "2")
    model = TabFM(
        task="classification" if num_classes else "regression",
        pretrained=False,
    )
    for parameter in model.parameters():
        if not parameter.any():
            torch.nn.init.normal_(parameter, std=0.02)

    x = TableTensor(
        numerical=torch.randn(31, 3),
        categorical=CategoricalTensor.from_tensor(torch.randint(2, (31, 2))),
    )
    x_context, x_query = x.split(24, dim=0)
    y_context = torch.randn(24, 1)
    if num_classes:
        y_context = torch.arange(24).remainder(num_classes).unsqueeze(-1)

    def run(offload: bool) -> list[torch.Tensor]:
        kwargs = {"num_estimators": 3, "estimator_batch_size": 2}
        model.fit(
            x_context,
            y_context,
            generator=torch.Generator().manual_seed(0),
            offload=offload,
            **kwargs,
        )
        predicted = model.predict(x_query)
        out = model(
            x_context,
            y_context,
            x_query,
            generator=torch.Generator().manual_seed(0),
            offload=offload,
            **kwargs,
        )
        return [predicted.numerical, out.numerical]

    for actual, expected in zip(run(True), run(False), strict=True):
        torch.testing.assert_close(
            actual=actual,
            expected=expected,
            atol=1e-4,
            rtol=1e-4,
        )
