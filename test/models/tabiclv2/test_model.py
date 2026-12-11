# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import copy
import warnings
from collections.abc import Iterator
from typing import Literal, cast

import pytest
import torch
from torch._dynamo.testing import CompileCounter

import sdm.processing as sp
from sdm import Recipe, TableTensor
from sdm.cache import Cache, Float8PerHead, KVCacheEntry, QuantizedTensor
from sdm.models import CompilationConfig, TabICLv2
from sdm.models.tabiclv2.model import _TabICLv2
from sdm.models.tabiclv2.row_embedding import RowEmbedding
from sdm.nn import Attention, TransformerBlock
from sdm.nn.attention_backend import TorchAttentionBackend
from sdm.testing import onlyCUDA, onlyFullTest, withCUDA


def _randomize_residual_exits(model: torch.nn.Module) -> None:
    # Transformer residual exits are zero-initialized, which would hide
    # masking bugs since padded rows and columns could not influence the
    # output even without masking. Randomizing them makes the equivalence
    # assertions below sensitive to leaking padding.
    with torch.no_grad():
        for block in model.modules():
            if not isinstance(block, TransformerBlock):
                continue
            block.attn.out_lin.weight.normal_(std=0.05)
            block.attn.out_lin.bias.normal_(std=0.05)
            # `mlp` is caller-injected, so find its last Linear (if any)
            # rather than assuming a Sequential.
            if block.mlp is None:
                continue
            linears = [
                m
                for m in block.mlp.modules()
                if isinstance(m, torch.nn.Linear)
            ]
            if linears:
                linears[-1].weight.normal_(std=0.05)
                linears[-1].bias.normal_(std=0.05)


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


@pytest.mark.parametrize("row_embedding", [False, True])
def test_fit_kv_cache_format(row_embedding: bool) -> None:
    backend = TorchAttentionBackend()
    backend.kv_cache_format = Float8PerHead()
    model = TabICLv2(
        pretrained=False,
        attention_backend=backend if row_embedding else {"icl": backend},
    )
    model.fit(x=torch.randn(5, 6), y=torch.randn(5, 1))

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


def test_row_embedding_max_keys_seqused_conflict() -> None:
    row_embedding = RowEmbedding(
        num_classes=2,
        channels=8,
        num_layers=1,
        num_heads=2,
        group_size=3,
        num_inducing_points=4,
        num_readout_tokens=2,
        norm_bias=True,
    )
    with pytest.raises(ValueError, match="max_keys"):
        row_embedding(
            x=torch.randn(6, 4),
            y=torch.tensor([0, 1]),
            train_mask=torch.tensor([False, True, False, False, True, False]),
            max_keys=1,
            seqused_train=torch.tensor(2, dtype=torch.int32),
        )


@withCUDA
@pytest.mark.parametrize("dtype", [torch.int64, torch.float32])
def test_seqused_train_padding(
    device: torch.device,
    dtype: torch.dtype,
) -> None:
    torch.manual_seed(0)
    model = TabICLv2(pretrained=False, device=device)
    _randomize_residual_exits(model)

    R_context, R_query, C = 11, 6, 5
    x_context = torch.randn(R_context, C, device=device)
    x_query = torch.randn(R_query, C, device=device)
    if dtype.is_floating_point:
        y_context = torch.randn(R_context, 1, device=device)
    else:
        y_context = torch.randint(0, 10, (R_context, 1), device=device)

    expected = model(x_context, y_context, x_query, recipe=Recipe())

    # Pad in-context rows with junk features and junk-but-valid targets, and
    # pad query rows with junk features. Neither may influence the true rows.
    # Padded targets repeat real ones so that padding cannot widen the class
    # set (which would change the number of output columns).
    x_context_padded = torch.cat(
        [x_context, torch.full((5, C), 123.0, device=device)]
    )
    y_context_padded = torch.cat([y_context, y_context[:5]])
    x_query_padded = torch.cat(
        [x_query, torch.full((3, C), -7.0, device=device)]
    )

    out = model(
        x_context_padded,
        y_context_padded,
        x_query_padded,
        recipe=Recipe(),
        seqused_train=torch.tensor(
            R_context,
            dtype=torch.int32,
            device=device,
        ),
    )

    assert out.size(-2) == R_query + 3
    # Masked and unmasked attention select different kernels, so allow
    # kernel-switch-scale noise; junk leaking through a masking bug would
    # show up as O(0.1) differences or NaN.
    torch.testing.assert_close(
        out.numerical[..., :R_query, :],
        expected.numerical,
        atol=1e-3,
        rtol=1e-3,
    )


@pytest.fixture
def ieee_matmul() -> Iterator[None]:
    # TF32 rounding depends on the matmul shapes used by batched caches.
    matmul = torch.backends.cuda.matmul
    attr = (
        "fp32_precision" if hasattr(matmul, "fp32_precision") else "allow_tf32"
    )
    previous = getattr(matmul, attr)
    try:
        setattr(matmul, attr, "ieee" if attr == "fp32_precision" else False)
        yield
    finally:
        setattr(matmul, attr, previous)


@withCUDA
@pytest.mark.parametrize("estimator_batch_size", [1, 2, None])
def test_seqused_train_batched(
    device: torch.device,
    estimator_batch_size: int | None,
    ieee_matmul: None,
) -> None:
    torch.manual_seed(0)
    model = TabICLv2(pretrained=False, device=device)
    _randomize_residual_exits(model)

    lengths = [4, 6, 8]
    R_context, R_query, C = 8, 4, 5
    x_context = torch.randn(len(lengths), R_context, C, device=device)
    x_query = torch.randn(len(lengths), R_query, C, device=device)
    # Every valid prefix holds the same classes, so the batched run and the
    # per-element runs produce matching output columns.
    y_context = (
        torch.arange(2, device=device)
        .repeat(len(lengths), R_context // 2)
        .view(len(lengths), R_context, 1)
    )
    seqused_train = torch.tensor(lengths, dtype=torch.int32, device=device)

    # 'num_estimators=None' would consume the leading dimension as the
    # estimator dimension; padded batched inputs must pin 'num_estimators'
    # explicitly to keep the batch interpretation.
    with pytest.raises(ValueError, match="num_estimators"):
        model(
            x_context,
            y_context,
            x_query,
            recipe=Recipe(),
            seqused_train=seqused_train,
        )

    out = model(
        x_context,
        y_context,
        x_query,
        recipe=Recipe(),
        num_estimators=3,
        estimator_batch_size=estimator_batch_size,
        seqused_train=seqused_train,
    )

    model.fit(
        x_context,
        y_context,
        recipe=Recipe(),
        num_estimators=3,
        estimator_batch_size=estimator_batch_size,
        seqused_train=seqused_train,
    )
    predicted = model.predict(x_query)
    torch.testing.assert_close(predicted.numerical, out.numerical)

    # Each batch element must match its individually unpadded forward pass.
    for i, length in enumerate(lengths):
        expected = model(
            x_context[i, :length],
            y_context[i, :length],
            x_query[i],
            recipe=Recipe(),
            num_estimators=3,
            estimator_batch_size=estimator_batch_size,
        )
        torch.testing.assert_close(
            out.numerical[:, i],
            expected.numerical,
            atol=1e-3,
            rtol=1e-3,
        )


@withCUDA
def test_seqused_train_fit_predict(device: torch.device) -> None:
    torch.manual_seed(0)
    model = TabICLv2(pretrained=False, device=device)
    _randomize_residual_exits(model)

    R_context, R_query, C = 11, 6, 5
    x_context = torch.randn(R_context, C, device=device)
    x_query = torch.randn(R_query, C, device=device)
    y_context = torch.randint(0, 10, (R_context, 1), device=device)

    model.fit(x_context, y_context, recipe=Recipe())
    expected = model.predict(x_query)
    model.clear()

    # A padded fit must cache masked key/value projections, and predict must
    # reuse the stored count automatically.
    x_context_padded = torch.cat(
        [x_context, torch.full((5, C), 123.0, device=device)]
    )
    y_context_padded = torch.cat([y_context, y_context[:5]])
    model.fit(
        x_context_padded,
        y_context_padded,
        recipe=Recipe(),
        seqused_train=torch.tensor(
            R_context,
            dtype=torch.int32,
            device=device,
        ),
    )
    out = model.predict(x_query)
    model.clear()

    torch.testing.assert_close(
        out.numerical,
        expected.numerical,
        atol=1e-3,
        rtol=1e-3,
    )


@withCUDA
@pytest.mark.parametrize("dtype", [torch.int64, torch.float32])
def test_seqused_cols_padding(
    device: torch.device,
    dtype: torch.dtype,
) -> None:
    torch.manual_seed(0)
    model = TabICLv2(pretrained=False, device=device)
    _randomize_residual_exits(model)

    R_context, R_query, C = 11, 6, 5
    x_context = torch.randn(R_context, C, device=device)
    x_query = torch.randn(R_query, C, device=device)
    if dtype.is_floating_point:
        y_context = torch.randn(R_context, 1, device=device)
    else:
        y_context = torch.randint(0, 10, (R_context, 1), device=device)

    expected = model(x_context, y_context, x_query, recipe=Recipe())

    # Junk-valued padded columns must not influence any prediction: they are
    # excluded from feature grouping and masked from row-wise attention.
    padding = torch.full((R_context, 3), 55.0, device=device)
    out = model(
        torch.cat([x_context, padding], dim=-1),
        y_context,
        torch.cat([x_query, padding[:R_query]], dim=-1),
        recipe=Recipe(),
        seqused_cols=torch.tensor(C, dtype=torch.int32, device=device),
    )

    torch.testing.assert_close(
        out.numerical,
        expected.numerical,
        atol=1e-3,
        rtol=1e-3,
    )


@withCUDA
def test_seqused_rows_and_cols_padding(device: torch.device) -> None:
    torch.manual_seed(0)
    model = TabICLv2(pretrained=False, device=device)
    _randomize_residual_exits(model)

    R_context, R_query, C = 11, 6, 5
    x_context = torch.randn(R_context, C, device=device)
    x_query = torch.randn(R_query, C, device=device)
    y_context = torch.randint(0, 10, (R_context, 1), device=device)

    expected = model(x_context, y_context, x_query, recipe=Recipe())

    # Combined bucketing: pad columns, in-context rows, and query rows at
    # once, exactly as a bucketed serving recipe would.
    x_context_padded = torch.cat(
        [
            torch.cat(
                [x_context, torch.full((R_context, 3), 55.0, device=device)],
                dim=-1,
            ),
            torch.full((5, C + 3), 123.0, device=device),
        ]
    )
    x_query_padded = torch.cat(
        [
            torch.cat(
                [x_query, torch.full((R_query, 3), 55.0, device=device)],
                dim=-1,
            ),
            torch.full((3, C + 3), -7.0, device=device),
        ]
    )
    y_context_padded = torch.cat([y_context, y_context[:5]])

    out = model(
        x_context_padded,
        y_context_padded,
        x_query_padded,
        recipe=Recipe(),
        seqused_train=torch.tensor(
            R_context,
            dtype=torch.int32,
            device=device,
        ),
        seqused_cols=torch.tensor(C, dtype=torch.int32, device=device),
    )

    torch.testing.assert_close(
        out.numerical[..., :R_query, :],
        expected.numerical,
        atol=1e-3,
        rtol=1e-3,
    )


@withCUDA
def test_seqused_cols_fit_predict(device: torch.device) -> None:
    torch.manual_seed(0)
    model = TabICLv2(pretrained=False, device=device)
    _randomize_residual_exits(model)

    R_context, R_query, C = 11, 6, 5
    x_context = torch.randn(R_context, C, device=device)
    x_query = torch.randn(R_query, C, device=device)
    y_context = torch.randint(0, 10, (R_context, 1), device=device)

    model.fit(x_context, y_context, recipe=Recipe())
    expected = model.predict(x_query)
    model.clear()

    # Predict must reuse the stored column count; query rows are padded to
    # the same column width as the fitted rows.
    padding = torch.full((R_context, 3), 55.0, device=device)
    model.fit(
        torch.cat([x_context, padding], dim=-1),
        y_context,
        recipe=Recipe(),
        seqused_cols=torch.tensor(C, dtype=torch.int32, device=device),
    )
    out = model.predict(torch.cat([x_query, padding[:R_query]], dim=-1))
    model.clear()

    torch.testing.assert_close(
        out.numerical,
        expected.numerical,
        atol=1e-3,
        rtol=1e-3,
    )


@withCUDA
@pytest.mark.parametrize("cached", [False, True])
@pytest.mark.parametrize("batched", [False, True])
def test_seqused_cpu_counts(
    device: torch.device, cached: bool, batched: bool
) -> None:
    model = TabICLv2(pretrained=False, device=device)
    _randomize_residual_exits(model)
    batch_shape = (2,) if batched else ()
    x_context = torch.randn(*batch_shape, 8, 8, device=device)
    x_query = torch.randn(*batch_shape, 3, 8, device=device)
    y_context = torch.arange(2, device=device).repeat(4).view(8, 1)
    y_context = y_context.expand(*batch_shape, 8, 1)
    counts = torch.tensor([4, 6] if batched else 4, dtype=torch.int32)
    columns = torch.tensor(5, dtype=torch.int32)
    original_counts = counts.clone()

    if cached:
        model.fit(
            x=x_context,
            y=y_context,
            recipe=Recipe(),
            num_estimators=1,
            seqused_train=counts.to(device),
            seqused_cols=columns.to(device),
        )
        expected = model.predict(x_query)
        model.fit(
            x=x_context,
            y=y_context,
            recipe=Recipe(),
            num_estimators=1,
            seqused_train=counts,
            seqused_cols=columns,
        )
        torch.testing.assert_close(counts, original_counts)
        assert columns == 5
        # A fit owns its counts even when no device transfer was necessary.
        counts.fill_(1)
        columns.fill_(1)
        actual = model.predict(x_query)
    else:
        expected = model(
            x_context=x_context,
            y_context=y_context,
            x_query=x_query,
            recipe=Recipe(),
            num_estimators=1,
            seqused_train=counts.to(device),
            seqused_cols=columns.to(device),
        )
        actual = model(
            x_context=x_context,
            y_context=y_context,
            x_query=x_query,
            recipe=Recipe(),
            num_estimators=1,
            seqused_train=counts,
            seqused_cols=columns,
        )
        torch.testing.assert_close(counts, original_counts)
        assert columns == 5
    assert counts.device.type == columns.device.type == "cpu"
    assert actual.device == device
    torch.testing.assert_close(actual.numerical, expected.numerical)


@onlyCUDA
def test_seqused_fit_cpu_predict_cuda() -> None:
    torch.manual_seed(0)
    model = TabICLv2(pretrained=False)
    _randomize_residual_exits(model)

    R_context, R_query, C = 11, 6, 5
    x_context = torch.randn(R_context, C)
    x_query = torch.randn(R_query, C)
    y_context = torch.randint(0, 10, (R_context, 1))

    model.fit(x_context, y_context, recipe=Recipe())
    model.to("cuda")
    expected = model.predict(x_query.to("cuda"))
    model.clear()

    # Counts cached by a CPU fit must follow the cached key/value
    # projections onto the predict device; only the per-estimator caches
    # are moved by the transfer stream, so replay has to move the counts
    # itself.
    model.to("cpu")
    x_context_padded = torch.cat(
        [
            torch.cat([x_context, torch.full((R_context, 3), 55.0)], dim=-1),
            torch.full((5, C + 3), 123.0),
        ]
    )
    y_context_padded = torch.cat([y_context, y_context[:5]])
    model.fit(
        x_context_padded,
        y_context_padded,
        recipe=Recipe(),
        seqused_train=torch.tensor(R_context, dtype=torch.int32),
        seqused_cols=torch.tensor(C, dtype=torch.int32),
    )
    model.to("cuda")
    x_query_padded = torch.cat(
        [x_query, torch.full((R_query, 3), 55.0)],
        dim=-1,
    ).to("cuda")
    out = model.predict(x_query_padded)
    model.clear()

    torch.testing.assert_close(
        out.numerical,
        expected.numerical,
        atol=1e-3,
        rtol=1e-3,
    )


@withCUDA
def test_seqused_train_compile(device: torch.device) -> None:
    torch._dynamo.reset()
    torch.manual_seed(0)
    model = TabICLv2(pretrained=False, device=device)
    _randomize_residual_exits(model)

    R_context, R_query, C = 11, 6, 5
    x_context = torch.randn(R_context + 5, C + 3, device=device)
    x_query = torch.randn(R_query, C + 3, device=device)
    y_context = torch.randint(0, 10, (R_context + 5, 1), device=device)
    seqused_train = torch.tensor(
        R_context,
        dtype=torch.int32,
        device=device,
    )
    seqused_cols = torch.tensor(C, dtype=torch.int32, device=device)

    expected = model(
        x_context,
        y_context,
        x_query,
        recipe=Recipe(),
        seqused_train=seqused_train,
        seqused_cols=seqused_cols,
    )

    # The padded route must compile without graph breaks. Counts are passed
    # as tensors, so the graph treats them as data rather than specializing.
    model.models["classification"].compile(fullgraph=True, backend="eager")
    out = model(
        x_context,
        y_context,
        x_query,
        recipe=Recipe(),
        seqused_train=seqused_train,
        seqused_cols=seqused_cols,
    )

    # Same tolerance as `test_compile`: with TF32 matmuls enabled (NGC
    # containers set `TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1`) the compiled and
    # eager in-place paths round differently by up to ~4e-4 (measured 2.9e-4
    # on torch 2.13, 4.2e-4 on torch 2.14).
    torch.testing.assert_close(
        out.numerical, expected.numerical, atol=5e-4, rtol=5e-3
    )


@withCUDA
def test_seqused_train_validates(device: torch.device) -> None:
    torch.manual_seed(0)
    model = TabICLv2(pretrained=False, device=device)
    _randomize_residual_exits(model)
    x_context = torch.randn(6, 5, device=device)
    x_query = torch.randn(2, 5, device=device)
    y_context = torch.randint(0, 10, (6, 1), device=device)

    with pytest.raises(ValueError, match=r"torch\.int32"):
        model(
            x_context,
            y_context,
            x_query,
            recipe=Recipe(),
            seqused_train=torch.tensor(6, device=device),
        )
    with pytest.raises(ValueError, match=r"torch\.int32"):
        model.fit(
            x_context,
            y_context,
            recipe=Recipe(),
            seqused_train=torch.tensor(6, device=device),
        )

    # Zero or negative counts would mask out every in-context row. They are
    # clamped like `seqused_cols` rather than rejected, since reading the
    # values off the device on every call would cost a synchronization in
    # the serving path this padding exists to speed up. The contract is
    # therefore degenerate-but-finite output, not an error.
    for count in (0, -1):
        out = model(
            x_context,
            y_context,
            x_query,
            recipe=Recipe(),
            seqused_train=torch.tensor(
                count,
                dtype=torch.int32,
                device=device,
            ),
        )
        assert torch.isfinite(out.numerical).all()

    # A clamped count behaves as though exactly one in-context row is valid.
    torch.manual_seed(0)
    clamped = model(
        x_context,
        y_context,
        x_query,
        recipe=Recipe(),
        seqused_train=torch.tensor(0, dtype=torch.int32, device=device),
    )
    torch.manual_seed(0)
    one_row = model(
        x_context,
        y_context,
        x_query,
        recipe=Recipe(),
        seqused_train=torch.tensor(1, dtype=torch.int32, device=device),
    )
    torch.testing.assert_close(clamped.numerical, one_row.numerical)


def test_seqused_cols_validates() -> None:
    model = TabICLv2(pretrained=False)
    x_context = torch.randn(6, 5)
    x_query = torch.randn(2, 5)
    y_context = torch.randint(0, 10, (6, 1))

    with pytest.raises(ValueError, match=r"torch\.int32"):
        model(
            x_context,
            y_context,
            x_query,
            recipe=Recipe(),
            seqused_cols=torch.tensor(5),
        )
    with pytest.raises(ValueError, match="scalar"):
        model(
            x_context,
            y_context,
            x_query,
            recipe=Recipe(),
            seqused_cols=torch.tensor([5], dtype=torch.int32),
        )


def test_seqused_requires_pass_through_recipe() -> None:
    model = TabICLv2(pretrained=False)
    x_context = torch.randn(6, 5)
    x_query = torch.randn(2, 5)
    y_context = torch.randint(0, 10, (6, 1))

    # The default recipe fits its state on the in-context rows, including
    # the padded ones, which would let padding influence predictions.
    with pytest.raises(ValueError, match="pass-through"):
        model(
            x_context,
            y_context,
            x_query,
            seqused_train=torch.tensor(6, dtype=torch.int32),
        )
    with pytest.raises(ValueError, match="pass-through"):
        model.fit(
            x_context,
            y_context,
            seqused_cols=torch.tensor(5, dtype=torch.int32),
        )

    # A fitted target step alone is rejected as well: `Standardize` would
    # derive its mean and scale from the padded targets, and the pass-through
    # features side cannot catch it through the column-layout check.
    recipe = Recipe(target=sp.Standardize())
    assert not recipe.features.requires_fit
    assert recipe.target.requires_fit
    with pytest.raises(ValueError, match="pass-through"):
        model(
            x_context,
            y_context,
            x_query,
            recipe=recipe,
            seqused_train=torch.tensor(6, dtype=torch.int32),
        )
    with pytest.raises(ValueError, match="pass-through"):
        model.fit(
            x_context,
            y_context,
            recipe=recipe,
            seqused_train=torch.tensor(6, dtype=torch.int32),
        )


def test_seqused_requires_layout_preserving_recipe() -> None:
    model = TabICLv2(pretrained=False)
    x_context = torch.randn(6, 5)
    x_query = torch.randn(2, 5)
    y_context = torch.randint(0, 10, (6, 1))

    # `SelectColumns` is stateless but drops columns, so the padded trailing
    # columns counted by `seqused_cols` would point at real data.
    with pytest.raises(ValueError, match="column layout"):
        model(
            x_context,
            y_context,
            x_query,
            recipe=Recipe(features=sp.SelectColumns(3)),
            seqused_cols=torch.tensor(4, dtype=torch.int32),
        )

    # Layout-changing steps nested inside a `Sequential` are found as well.
    with pytest.raises(ValueError, match="column layout"):
        model(
            x_context,
            y_context,
            x_query,
            recipe=Recipe(features=[sp.Identity(), sp.SelectColumns(3)]),
            seqused_train=torch.tensor(6, dtype=torch.int32),
        )

    # A user callable may do anything to the columns, so it can never be
    # verified to preserve the layout.
    with pytest.raises(ValueError, match="column layout"):
        model.fit(
            x_context,
            y_context,
            recipe=Recipe(features=sp.Callable(lambda table: table)),
            seqused_cols=torch.tensor(4, dtype=torch.int32),
        )

    # Subclasses of allowlisted processors (and of the traversed containers)
    # may override the transform, so only exact types are verified.
    class SubclassedIdentity(sp.Identity):
        pass

    with pytest.raises(ValueError, match="column layout"):
        model(
            x_context,
            y_context,
            x_query,
            recipe=Recipe(features=SubclassedIdentity()),
            seqused_cols=torch.tensor(4, dtype=torch.int32),
        )


@pytest.mark.parametrize("nested", [False, True])
def test_seqused_rejects_reordered_targets(nested: bool) -> None:
    model = TabICLv2(pretrained=False)
    x = torch.randn(6, 5)
    y = torch.tensor([[0], [1], [0], [1], [0], [0]])
    query = torch.randn(2, 5)
    reverse = sp.Callable(
        lambda table: table[..., torch.arange(table.size(-2) - 1, -1, -1), :]
    )
    recipe = Recipe(target=[sp.Identity(), reverse] if nested else reverse)
    counts = torch.tensor(4, dtype=torch.int32)

    # Reversing targets would move padded labels into unmasked context rows.
    with pytest.raises(ValueError, match="target processing"):
        model(x, y, query, recipe=recipe, seqused_train=counts)
    with pytest.raises(ValueError, match="target processing"):
        model.fit(x, y, recipe=recipe, seqused_train=counts)


def test_seqused_layout_preserving_recipe() -> None:
    torch.manual_seed(0)
    model = TabICLv2(pretrained=False)
    _randomize_residual_exits(model)

    R_context, R_query, C = 11, 6, 5
    x_context = torch.randn(R_context, C)
    x_query = torch.randn(R_query, C)
    y_context = torch.randint(0, 10, (R_context, 1))

    padding = torch.full((R_context, 3), 55.0)
    x_context_padded = torch.cat([x_context, padding], dim=-1)
    x_query_padded = torch.cat([x_query, padding[:R_query]], dim=-1)
    seqused_cols = torch.tensor(C, dtype=torch.int32)

    # The plain pass-through recipe keeps working with padded inputs.
    expected = model(
        x_context_padded,
        y_context,
        x_query_padded,
        recipe=Recipe(),
        seqused_cols=seqused_cols,
    )

    # `Identity` and `Clip` keep every column in place, so they combine with
    # padding counts; with non-binding bounds, the output matches the plain
    # pass-through recipe exactly.
    out = model(
        x_context_padded,
        y_context,
        x_query_padded,
        recipe=Recipe(features=[sp.Identity(), sp.Clip(-1e6, 1e6)]),
        seqused_cols=seqused_cols,
    )

    torch.testing.assert_close(out.numerical, expected.numerical)


def test_seqused_train_hierarchical_unsupported() -> None:
    model = TabICLv2(pretrained=False)
    num_classes = 11
    x_context = torch.randn(num_classes, 5)
    x_query = torch.randn(2, 5)
    y_context = torch.arange(num_classes).view(num_classes, 1)

    # Hierarchical nodes re-group the in-context rows by class, so the
    # "only the first `seqused_train` rows are valid" contract no longer
    # describes any node.
    with pytest.raises(ValueError, match="hierarchical"):
        model(
            x_context,
            y_context,
            x_query,
            recipe=Recipe(),
            seqused_train=torch.tensor(
                num_classes,
                dtype=torch.int32,
            ),
        )


def test_seqused_train_max_flat_classes() -> None:
    # Exactly as many classes as the flat ICL head supports is the boundary
    # of the hierarchical rejection above: padding must still be accepted
    # there and must not leak into the true rows.
    torch.manual_seed(0)
    model = TabICLv2(pretrained=False)
    _randomize_residual_exits(model)
    num_classes = model.models["classification"].icl_block.num_classes
    x_context = torch.randn(num_classes, 5)
    x_query = torch.randn(3, 5)
    y_context = torch.arange(num_classes).view(num_classes, 1)

    expected = model(x_context, y_context, x_query, recipe=Recipe())

    out = model(
        torch.cat([x_context, torch.full((4, 5), 123.0)]),
        torch.cat([y_context, y_context[:4]]),
        x_query,
        recipe=Recipe(),
        seqused_train=torch.tensor(num_classes, dtype=torch.int32),
    )

    assert out.size(-1) == num_classes
    torch.testing.assert_close(
        out.numerical,
        expected.numerical,
        atol=1e-3,
        rtol=1e-3,
    )


@withCUDA
def test_seqused_train_out_of_range_clamped(device: torch.device) -> None:
    torch.manual_seed(0)
    model = TabICLv2(pretrained=False, device=device)
    _randomize_residual_exits(model)

    R_context = 9
    x_context = torch.randn(R_context, 5, device=device)
    x_query = torch.randn(3, 5, device=device)
    y_context = torch.randint(0, 10, (R_context, 1), device=device)

    def count(value: int) -> torch.Tensor:
        return torch.tensor(value, dtype=torch.int32, device=device)

    # Over-counts clamp to the true row count: the key mask saturates and
    # so must the `QASSMax` key length, or the over-count would silently
    # re-temper the attention logits against rows that do not exist. Both
    # counts take the masked kernel path, so the outputs match exactly.
    exact = model(
        x_context,
        y_context,
        x_query,
        recipe=Recipe(),
        seqused_train=count(R_context),
    )
    over = model(
        x_context,
        y_context,
        x_query,
        recipe=Recipe(),
        seqused_train=count(R_context + 5),
    )
    torch.testing.assert_close(over.numerical, exact.numerical)

    # The replay path bounds the count by the cached key length instead.
    model.fit(
        x_context, y_context, recipe=Recipe(), seqused_train=count(R_context)
    )
    expected = model.predict(x_query)
    model.fit(
        x_context,
        y_context,
        recipe=Recipe(),
        seqused_train=count(R_context + 5),
    )
    torch.testing.assert_close(
        model.predict(x_query).numerical,
        expected.numerical,
    )


@withCUDA
def test_seqused_cols_out_of_range_clamped(device: torch.device) -> None:
    torch.manual_seed(0)
    model = TabICLv2(pretrained=False, device=device)
    _randomize_residual_exits(model)

    x_context = torch.randn(9, 5, device=device)
    x_query = torch.randn(3, 5, device=device)
    y_context = torch.randint(0, 10, (9, 1), device=device)

    # Over-counts clamp to the true width (degenerate but memory-safe).
    full = model(
        x_context,
        y_context,
        x_query,
        recipe=Recipe(),
        seqused_cols=torch.tensor(5, dtype=torch.int32, device=device),
    )
    over = model(
        x_context,
        y_context,
        x_query,
        recipe=Recipe(),
        seqused_cols=torch.tensor(7, dtype=torch.int32, device=device),
    )
    torch.testing.assert_close(over.numerical, full.numerical)

    # Under-counts clamp to one valid column everywhere (feature grouping
    # and the row-attention key mask alike), so they match an explicit
    # count of one instead of masking every real column token.
    one = model(
        x_context,
        y_context,
        x_query,
        recipe=Recipe(),
        seqused_cols=torch.tensor(1, dtype=torch.int32, device=device),
    )
    for count in (0, -3):
        under = model(
            x_context,
            y_context,
            x_query,
            recipe=Recipe(),
            seqused_cols=torch.tensor(
                count,
                dtype=torch.int32,
                device=device,
            ),
        )
        assert torch.isfinite(under.numerical).all()
        torch.testing.assert_close(under.numerical, one.numerical)


def test_seqused_cols_table_tensor_warns() -> None:
    model = TabICLv2(pretrained=False)
    table = TableTensor(
        columns={"numerical": ["a", "b", "c", "d"], "datetime": ["t"]},
        numerical=torch.randn(12, 4),
        datetime=torch.arange(12, dtype=torch.int64).view(12, 1),
    )
    y_context = torch.randint(0, 10, (9, 1))

    # `seqused_cols` counts the numerical block; table columns beyond it are
    # dropped before masking, which deserves a warning so callers do not
    # compute the count from the table width. The call also emits the
    # generic ignored-columns warning, so record all and match ours.
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        model(
            table[:9],
            y_context,
            table[9:],
            recipe=Recipe(),
            seqused_cols=torch.tensor(3, dtype=torch.int32),
        )

    assert any("numerical block" in str(entry.message) for entry in record)


@onlyFullTest
@withCUDA
def test_autocast_compile(device: torch.device) -> None:
    torch._dynamo.reset()
    torch.manual_seed(0)
    model = TabICLv2(pretrained=False, device=device)

    R_context, R_query, C = 5, 3, 6
    x_context = torch.randn(R_context, C, device=device)
    x_query = torch.randn(R_query, C, device=device)
    y_context = torch.randint(0, 10, (R_context, 1), device=device)
    dtype = torch.float16 if device.type == "cuda" else torch.bfloat16

    with torch.autocast(device_type=device.type, dtype=dtype):
        expected = model(x_context, y_context, x_query, recipe=Recipe())
        model.fit(x_context, y_context, recipe=Recipe())
        expected_predicted = model.predict(x_query)
        model.clear()

    # The serving recipe wraps autocast around the compiled sub-models,
    # including the cache-record and cache-replay routes.
    model.models["classification"].compile(fullgraph=True, backend="eager")
    with torch.autocast(device_type=device.type, dtype=dtype):
        out = model(x_context, y_context, x_query, recipe=Recipe())
        model.fit(x_context, y_context, recipe=Recipe())
        predicted = model.predict(x_query)
        model.clear()

    torch.testing.assert_close(out.numerical, expected.numerical)
    torch.testing.assert_close(
        predicted.numerical,
        expected_predicted.numerical,
    )


@withCUDA
def test_batch_size_limit_matches_unchunked(device: torch.device) -> None:
    torch.manual_seed(0)
    model = TabICLv2(pretrained=False, device=device)
    _randomize_residual_exits(model)

    R_context, R_query, C = 12, 5, 6
    x_context = torch.randn(R_context, C, device=device)
    x_query = torch.randn(R_query, C, device=device)
    y_context = torch.randint(0, 10, (R_context, 1), device=device)

    # A pass-through recipe keeps the comparison deterministic: the default
    # recipe draws from the global generator on every call.
    expected = model(x_context, y_context, x_query, recipe=Recipe())
    out = model(
        x_context,
        y_context,
        x_query,
        recipe=Recipe(),
        batch_size_limit=1,
    )
    torch.testing.assert_close(
        out.numerical,
        expected.numerical,
        atol=1e-3,
        rtol=1e-3,
    )

    # `predict` replays the keyword arguments captured by `fit`, so the
    # memory cap set at fit time also bounds the cached replay.
    model.fit(x_context, y_context, recipe=Recipe(), batch_size_limit=1)
    predicted = model.predict(x_query)
    model.clear()
    torch.testing.assert_close(
        predicted.numerical,
        expected.numerical,
        atol=1e-3,
        rtol=1e-3,
    )


@withCUDA
@pytest.mark.parametrize("field", ["seqused_train", "seqused_cols"])
def test_seqused_fit_owns_counts(device: torch.device, field: str) -> None:
    model = TabICLv2(pretrained=False, device=device)
    _randomize_residual_exits(model)
    x_context = torch.randn(6, 5, device=device)
    y_context = torch.tensor([[0], [1], [0], [1], [0], [1]], device=device)
    x_query = torch.randn(2, 5, device=device)
    count = torch.tensor(2, dtype=torch.int32, device=device)

    model.fit(
        x=x_context,
        y=y_context,
        recipe=Recipe(),
        seqused_train=count if field == "seqused_train" else None,
        seqused_cols=count if field == "seqused_cols" else None,
    )
    expected = model.predict(x_query)
    count.fill_(4)
    actual = model.predict(x_query)
    torch.testing.assert_close(actual.numerical, expected.numerical)
