# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import copy
from typing import Literal, cast

import pytest
import torch
from torch._dynamo.testing import CompileCounter

from sdm import Recipe, TableTensor
from sdm.cache import Cache, Float8PerHead, KVCacheEntry, QuantizedTensor
from sdm.models import CompilationConfig, TabICLv2
from sdm.models.tabiclv2.model import _TabICLv2
from sdm.models.tabiclv2.row_embedding import RowEmbedding
from sdm.nn import Attention, InducedTransformerBlock
from sdm.nn.attention_backend import FP8AttentionBackend
from sdm.testing import onlyCUDA, onlyFullTest, withCUDA


@withCUDA
@pytest.mark.parametrize("dtype", [torch.int64, torch.float32])
@pytest.mark.parametrize("shape", [(), (2,)])
def test_forward(
    device: torch.device,
    dtype: torch.dtype,
    shape: tuple[int, ...],
) -> None:
    model = TabICLv2(pretrained=False, device=device)
    if device.type == "cpu":
        assert repr(model) == "TabICLv2()"
    else:
        assert repr(model) == "TabICLv2(device=cuda:0)"

    R_context, R_query, C = 5, 3, 6

    x_context = torch.randn(*shape, R_context, C, device=device)
    x_query = torch.randn(*shape, R_query, C, device=device)
    if dtype.is_floating_point:
        y_context = torch.randn((*shape, R_context, 1), device=device)
        torch.manual_seed(1)
        out = model(x_context, y_context, x_query)
        assert out.size() == (R_query, 999)
        assert (out.numerical.diff(dim=-1) >= 0).all()
    else:
        y_context = torch.randint(
            low=0,
            high=10,
            size=(R_context, 1),
            device=device,
        ).expand(*shape, -1, -1)
        num_classes = len(y_context.unique())
        torch.manual_seed(1)
        out = model(x_context, y_context, x_query)
        assert out.size() == (R_query, num_classes)

    assert out.dtype == x_query.dtype
    assert out.device == x_query.device
    assert torch.is_inference(out)

    torch.manual_seed(1)
    model.fit(x_context, y_context)
    assert model._cache is not None
    assert model._cache.size() > 0
    assert model.predict(x_query).allclose(out)
    model.clear()


@withCUDA
@pytest.mark.parametrize("cached", [False, True])
def test_autocast_output_is_float32(
    device: torch.device,
    cached: bool,
) -> None:
    model = TabICLv2(pretrained=False, device=device)
    x_context = torch.randn(5, 6, device=device)
    y_context = torch.randn(5, 1, device=device)
    x_query = torch.randn(3, 6, device=device)
    dtype = torch.float16 if device.type == "cuda" else torch.bfloat16

    with torch.autocast(device_type=device.type, dtype=dtype):
        if cached:
            model.fit(x_context, y_context, recipe=Recipe())
            out = model.predict(x_query)
        else:
            out = model(x_context, y_context, x_query, recipe=Recipe())

    assert out.numerical.dtype == torch.float32


@withCUDA
@pytest.mark.parametrize(
    "y_context",
    [
        torch.arange(2)[:, None],  # classification
        torch.tensor([[0.0], [1.0]]),  # regression
    ],
)
def test_autocast_preserves_gradients_in_forward(
    device: torch.device,
    y_context: torch.Tensor,
) -> None:
    model = TabICLv2(pretrained=False, device=device)
    model.train()
    x_context = torch.eye(2, device=device)
    y_context = y_context.to(device)
    x_query = torch.ones(1, 2, device=device)
    dtype = torch.float16 if device.type == "cuda" else torch.bfloat16

    with torch.autocast(device_type=device.type, dtype=dtype):
        out = model(x_context, y_context, x_query)

    assert not torch.is_inference(out.numerical)
    out.numerical.sum().backward()
    assert any(p.grad is not None for p in model.parameters())


@pytest.mark.parametrize("estimator_batch_size", [1, 2, None])
def test_train_mode_preserves_gradients_with_ensembling(
    estimator_batch_size: int | None,
) -> None:
    model = TabICLv2(pretrained=False)
    model.train()
    x_context = torch.eye(2)
    y_context = torch.tensor([[0.0], [1.0]])
    x_query = torch.ones(1, 2)

    out = model(
        x_context=x_context,
        y_context=y_context,
        x_query=x_query,
        num_estimators=3,
        estimator_batch_size=estimator_batch_size,
    )

    assert not torch.is_inference(out.numerical)
    out.numerical.sum().backward()
    assert any(p.grad is not None for p in model.parameters())


@pytest.mark.parametrize("batch_shape", [(), (2,)])
@pytest.mark.parametrize("estimator_batch_size", [1, 2, None])
def test_num_estimators(
    batch_shape: tuple[int, ...], estimator_batch_size: int | None
) -> None:
    model = TabICLv2(pretrained=False)

    R_context, R_query, C = 5, 3, 6

    x_context = torch.randn(*batch_shape, R_context, C)
    x_query = torch.randn(*batch_shape, R_query, C)
    y_context = torch.randn(*batch_shape, R_context, 1)

    out = model(
        x_context=x_context,
        y_context=y_context,
        x_query=x_query,
        num_estimators=3,
        estimator_batch_size=estimator_batch_size,
    )
    assert out.size() == (*batch_shape, R_query, 999)

    model.fit(x_context, y_context, num_estimators=3)
    assert model._cache is not None
    assert 0 in model._cache
    assert 1 in model._cache
    assert model._cache.size() > 0
    assert model._cache.is_cpu

    out = model.predict(x_query)
    assert out.size() == (*batch_shape, R_query, 999)
    model.clear()


@pytest.mark.parametrize(
    ("kv_cache_format", "row_embedding"),
    [({"icl": "fp8_per_head"}, False), ("fp8_per_head", True)],
)
def test_fit_kv_cache_format(
    kv_cache_format: str | dict[str, str],
    row_embedding: bool,
) -> None:
    model = TabICLv2(pretrained=False)
    model.fit(
        x=torch.randn(5, 6),
        y=torch.randn(5, 1),
        kv_cache_format=kv_cache_format,
    )

    assert model._cache is not None
    quantized = {
        (
            str(key).split(".")[0],
            isinstance(entry.key, QuantizedTensor),
            isinstance(entry.value, QuantizedTensor),
        )
        for key, entry in cast(Cache, model._cache[0]).items()
        if isinstance(entry, KVCacheEntry)
    }
    assert quantized == {
        ("row_embedding", row_embedding, row_embedding),
        ("icl_block", True, True),
    }


@withCUDA
def test_row_embedding_mixed_radix_digit(device: torch.device) -> None:
    row_embedding = RowEmbedding(
        num_classes=10,
        channels=8,
        num_layers=2,
        num_heads=2,
        group_size=3,
        num_inducing_points=4,
        num_readout_tokens=2,
        norm_bias=True,
        device=device,
    )
    for module in row_embedding.modules():
        # Randomly initialize to return non-zero output
        if isinstance(module, Attention):
            torch.nn.init.normal_(module.out_lin.weight, std=0.02)

    x = torch.randn(8, 6, device=device)

    # The labels 5 * a + b and 5 * b + a decompose into the digits (a, b) and
    # (b, a) under bases [5, 5], so averaging over digits must be invariant
    # to swapping them:
    a = torch.tensor([4, 0, 1, 2, 3], device=device)
    b = torch.tensor([4, 1, 2, 3, 0], device=device)
    y = 5 * a + b
    y_swapped = 5 * b + a
    out = row_embedding(x, y, num_classes=25)
    torch.testing.assert_close(
        out,
        row_embedding(x, y_swapped, num_classes=25),
    )


def test_tabiclv2_hierarchical_log_probs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class IdentityRowEmbedding(torch.nn.Module):
        def forward(
            self,
            x: torch.Tensor,
            y: torch.Tensor,
            *,
            num_classes: int | None = None,
            cache: object | None = None,
        ) -> torch.Tensor:
            return x

    class StubICLBlock(torch.nn.Module):
        temperature = 0.9

        def forward(
            self,
            x: torch.Tensor,
            y: torch.Tensor,
            *,
            num_classes: int | None = None,
            cache: object | None = None,
        ) -> torch.Tensor:
            assert num_classes == 3
            test_size = x.size(-2) - y.size(-1)
            log_probs = x.new_tensor([0.15, 0.45, 0.4]).log()
            return log_probs.expand(test_size, -1).mul(self.temperature)

    model = _TabICLv2(
        num_classes=2,
        num_quantiles=0,
        channels=8,
        num_embedding_layers=1,
        num_embedding_heads=2,
        num_inducing_points=4,
        group_size=3,
        num_readout_tokens=2,
        num_icl_layers=1,
        num_icl_heads=2,
        norm_bias=True,
    )
    monkeypatch.setattr(model, "row_embedding", IdentityRowEmbedding())
    monkeypatch.setattr(model, "icl_block", StubICLBlock())

    y = torch.tensor([0, 1, 2])
    out = model(torch.randn(5, 4), y, num_classes=3)

    probabilities = torch.tensor([0.15, 0.45, 0.4]).expand(2, -1)
    expected = probabilities.log().mul(0.9)
    torch.testing.assert_close(out, expected)


@withCUDA
@pytest.mark.parametrize("estimator_batch_size", [1, 2, None])
def test_tabiclv2_many_classes_forward_and_cache(
    device: torch.device,
    estimator_batch_size: int | None,
) -> None:
    torch.manual_seed(1)
    model = TabICLv2(pretrained=False, device=device)
    num_classes, test_size = 11, 2
    x_context = torch.randn(num_classes, 6, device=device)
    x_query = torch.randn(test_size, 6, device=device)
    y_context = torch.arange(
        num_classes,
        dtype=torch.int32,
        device=device,
    ).unsqueeze(-1)

    torch.manual_seed(1)
    out = model(x_context, y_context, x_query, num_estimators=3)

    assert out.size() == (test_size, num_classes)
    probabilities = out.numerical
    torch.testing.assert_close(
        probabilities.sum(dim=-1),
        torch.ones(test_size, device=device),
    )

    torch.manual_seed(1)
    model.fit(
        x=x_context,
        y=y_context,
        num_estimators=3,
        estimator_batch_size=estimator_batch_size,
    )
    assert model.predict(x_query).allclose(out)


@onlyCUDA
@onlyFullTest
@pytest.mark.usefixtures("compilation")
@pytest.mark.parametrize("dtype", [torch.int64, torch.float32])
def test_compile(dtype: torch.dtype) -> None:
    model = TabICLv2(pretrained=False, device="cuda")

    R_context, R_query, C = 5, 3, 6
    x_context = torch.randn(R_context, C, device="cuda")
    x_query = torch.randn(R_query, C, device="cuda")

    if dtype.is_floating_point:
        y_context = torch.randn(R_context, 1, device="cuda")
    else:
        y_context = torch.randint(0, 10, size=(R_context, 1), device="cuda")

    torch.manual_seed(1)
    expected = model(x_context, y_context, x_query)
    submodel = model.models[
        "regression" if dtype.is_floating_point else "classification"
    ]
    submodel.compile(fullgraph=True)

    torch.manual_seed(1)
    predicted = model(x_context, y_context, x_query)
    assert predicted.allclose(expected, atol=5e-4, rtol=5e-3)
    assert torch.is_inference(predicted)

    torch.manual_seed(1)
    model.fit(x_context, y_context)
    predicted = model.predict(x_query)
    assert predicted.allclose(expected, atol=5e-4, rtol=5e-3)
    assert torch.is_inference(predicted)


@pytest.mark.usefixtures("compilation")
@pytest.mark.parametrize("task", ["classification", "regression"])
def test_compile_predict(
    task: Literal["classification", "regression"],
) -> None:
    counter = CompileCounter()
    model = TabICLv2(
        task=task,
        pretrained=False,
        compilation_config=CompilationConfig(
            torch_compile_kwargs={"backend": counter, "fullgraph": True}
        ),
    )
    for parameter in model.parameters():
        if not parameter.any():
            torch.nn.init.normal_(parameter, std=0.02)

    # Fits with other rows, columns, estimator batches and up to 10 classes
    # share one graph; more classes run uncompiled.
    fits = (
        # (rows, columns, estimator batch size, classes, query rows)
        (48, 4, 2, 3, 2),
        (60, 9, 6, 10, 8),
        (60, 5, 2, 12, 8),
    )
    for rows, columns, estimator_batch_size, classes, query in fits:
        x = TableTensor.from_tensor(torch.randn(rows, columns))
        context = rows - query
        y = torch.randn(context, 1)
        if task == "classification":
            y = torch.arange(context).remainder(classes).unsqueeze(-1)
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
) -> None:
    if backend == "fp8":
        if device.type != "cuda":
            pytest.skip("FP8AttentionBackend requires CUDA")
        pytest.importorskip("triton")
        capability = torch.cuda.get_device_capability()
        if capability not in {(8, 9), (9, 0), (12, 0), (12, 1)}:
            pytest.skip("FP8AttentionBackend does not support this GPU")
    model = TabICLv2(pretrained=False, device=device)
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
