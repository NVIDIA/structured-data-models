# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import copy
import functools
from typing import Literal

import pytest
import torch
from torch._dynamo.testing import CompileCounter

from sdm import CategoricalTensor, TableTensor
from sdm.cache import Float8PerHead
from sdm.models import CompilationConfig, TabFM
from sdm.models.tabfm import model as tabfm_module
from sdm.nn import InducedTransformerBlock
from sdm.nn.attention_backend import FP8AttentionBackend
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


@withCUDA
@pytest.mark.parametrize("backend", ["torch", "fp8"])
def test_forward_matches_fit_predict_fp8_kv_cache(
    backend: Literal["torch", "fp8"],
    device: torch.device,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if backend == "fp8":
        if device.type != "cuda":
            pytest.skip("FP8AttentionBackend requires CUDA")
        pytest.importorskip("triton")
        capability = torch.cuda.get_device_capability()
        if capability not in {(8, 9), (9, 0), (12, 0), (12, 1)}:
            pytest.skip("FP8AttentionBackend does not support this GPU")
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
    model = TabFM(task="classification", pretrained=False, device=device)
    for parameter in model.parameters():
        if not parameter.any():
            torch.nn.init.normal_(parameter, std=0.02)
    for module in model.modules():
        if isinstance(module, InducedTransformerBlock):
            module.output_block.attn.kv_cache_format = Float8PerHead()
    for layer in model.models["classification"].icl_block.layers:
        layer.attn.kv_cache_format = Float8PerHead()
        if backend == "fp8":
            layer.attn.sdpa.backend = FP8AttentionBackend()
    x = torch.randn(300, 6, device=device)
    y = (x.sum(dim=-1, keepdim=True) > 0).long()

    with torch.autocast(
        device.type,
        dtype=torch.float16,
        enabled=device.type == "cuda",
    ):
        expected = model(
            x_context=x[:200],
            y_context=y[:200],
            x_query=x[200:],
            generator=torch.Generator(device).manual_seed(0),
        )
        model.fit(
            x=x[:200],
            y=y[:200],
            generator=torch.Generator(device).manual_seed(0),
        )
        actual = model.predict(x[200:])

    # Forward runs the ICL layers over all rows at once, so fp16 rounds the
    # context rows differently than `fit`.
    torch.testing.assert_close(
        actual=actual.numerical,
        expected=expected.numerical,
        atol=1e-5 if device.type == "cpu" else 5e-3,
        rtol=1.3e-6 if device.type == "cpu" else 0,
    )
