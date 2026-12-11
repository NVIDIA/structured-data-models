# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import copy
import pickle
import weakref
from collections.abc import Mapping
from typing import Any, ClassVar, Literal, cast

import pandas as pd
import pytest
import torch
from torch import Tensor
from torch._dynamo.testing import CompileCounter

import sdm
import sdm.processing as sp
from sdm import (
    CategoricalTensor,
    ColumnarTensor,
    RelatedTables,
    StringTensor,
    Stype,
    TableTensor,
)
from sdm.cache import Float8PerHead, Int8KeyFloat8Value, KVCacheFormat
from sdm.models import Callback, KumoForecast, KumoTabular
from sdm.models.base.compile import compile_model
from sdm.nn.attention_backend import AttentionBackend, TorchAttentionBackend
from sdm.testing import onlyCUDA, onlyMPS


def _build(
    task: Literal["classification", "regression"],
    size: Literal["small", "medium", "large"],
    *,
    attention_backend: str
    | AttentionBackend
    | Mapping[str, str | AttentionBackend] = "torch",
) -> KumoTabular:
    model = KumoTabular(
        task=task,
        size=size,
        pretrained=False,
        attention_backend=attention_backend,
    )
    # Residual branches are zero-initialized, so an untrained model maps every
    # row onto the same constant. Randomize them to make the prediction depend
    # on the features it is given.
    for parameter in model.parameters():
        if not parameter.any():
            torch.nn.init.normal_(parameter, std=0.02)
    return model


def _uncompiled(model: KumoTabular) -> KumoTabular:
    # Copies of a fitted model predict without compiling.
    return copy.deepcopy(model)


@pytest.fixture
def cls_model(size: Literal["small", "medium", "large"]) -> KumoTabular:
    return _build("classification", size)


@pytest.fixture
def reg_model(size: Literal["small", "medium", "large"]) -> KumoTabular:
    return _build("regression", size)


@pytest.fixture(params=["small", "medium", "large"])
def size(
    request: pytest.FixtureRequest,
) -> Literal["small", "medium", "large"]:
    return request.param


def _features(stype: Stype = Stype.categorical) -> tuple[TableTensor, ...]:
    numerical = torch.tensor(
        [
            [100.0, 200.0],
            [101.0, 201.0],
            [102.0, 202.0],
            [103.0, 203.0],
            [104.0, 204.0],
        ]
    )
    label = torch.tensor([[0], [1], [0], [0], [1]])
    if stype == Stype.categorical:
        x = TableTensor(
            columns={Stype.numerical: ("n0", "n1"), Stype.categorical: ("c",)},
            numerical=numerical,
            categorical=CategoricalTensor.from_tensor(label),
        )
    else:
        x = TableTensor(
            columns={Stype.numerical: ("n0", "n1", "c")},
            numerical=torch.cat((numerical, label.float()), dim=-1),
        )
    return x.split(3, dim=0)


def _cls_target(num_classes: int = 3) -> TableTensor:
    return TableTensor(
        columns={Stype.categorical: ("target",)},
        categorical=CategoricalTensor(
            code=torch.tensor([[0], [num_classes - 1], [0]]),
            categories=(torch.arange(num_classes).mul(10),),
        ),
    )


def _reg_target(offset: float = 0.0) -> TableTensor:
    values = torch.tensor([[10.0], [20.0], [30.0]])
    return TableTensor.from_tensor(values + offset)


def _recipe() -> sp.Recipe:
    return sp.Recipe(
        features=[sp.ToNumerical()],
        target=sp.StypeDispatch(numerical=sp.Standardize()),
        output=[sp.AverageEstimators()],
    )


class CaptureInputs(Callback):
    def __init__(self) -> None:
        self.inputs: list[TableTensor] = []

    def on_query_preprocessing_end(
        self,
        model: torch.nn.Module,
        x: TableTensor,
        related_tables: RelatedTables[TableTensor] | None,
    ) -> tuple[TableTensor, RelatedTables[TableTensor] | None]:
        self.inputs.append(x)
        return x, related_tables


def test_forward(
    cls_model: KumoTabular,
    reg_model: KumoTabular,
) -> None:
    x_context, x_query = _features()

    out = cls_model(x_context, _cls_target(), x_query, recipe=_recipe())

    assert out.size() == (2, 3)
    assert out.numerical_columns == ("0", "10", "20")
    assert out.dtype == x_query.dtype
    assert torch.is_inference(out)

    x_context, x_query = _features(Stype.numerical)
    out = reg_model(
        x_context,
        _reg_target(),
        x_query,
        recipe=_recipe(),
    )

    assert out.size() == (2, 999)
    assert out.numerical_columns == tuple(f"q{i:03d}" for i in range(1, 1000))


@pytest.mark.parametrize("grad_enabled", [False, True])
def test_column_padding_parity(grad_enabled: bool) -> None:
    model = _build("classification", "small").models["classification"]
    model.train()

    # Both tables hold 3 context rows followed by 2 query rows. The first table
    # holds 2 real columns followed by padding, the second fills the batch.
    num_columns = torch.tensor([2, 5])
    categorical_mask = torch.tensor(
        [
            [False, True, False, False, False],
            [False, True, False, True, False],
        ]
    )
    x = torch.randn(2, 5, 5)
    x = x.where(~categorical_mask[:, None], torch.randint_like(x, 3))
    # Missing values in the first valid column of each table, in a context
    # and a query row.
    x[0, [0, 3], 0] = float("nan")
    x[1, [0, 3], 0] = float("nan")
    y = torch.randint(2, (2, 3))
    x.requires_grad_()

    with torch.set_grad_enabled(grad_enabled):
        expected = torch.stack(
            [
                model(
                    x=x[0, :, :2],
                    y=y[0],
                    categorical_mask=categorical_mask[0, :2],
                ),
                model(x=x[1], y=y[1], categorical_mask=categorical_mask[1]),
            ]
        )
        actual = model.forward_train(
            x=x,
            y=y,
            categorical_mask=categorical_mask,
            num_columns=num_columns,
        )
    torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4)

    if not grad_enabled:
        return
    actual.square().mean().backward()
    assert x.grad is not None
    assert x.grad[0, :, 2:].count_nonzero() == 0
    assert all(
        parameter.grad is not None and parameter.grad.isfinite().all()
        for parameter in model.parameters()
        if parameter.requires_grad
    )


def test_categorical_features_are_marked(cls_model: KumoTabular) -> None:
    target = _cls_target()

    x_context, x_query = _features(Stype.categorical)
    categorical = cls_model(x_context, target, x_query, recipe=_recipe())
    # Declaring the same column numerical leaves the features handed to the
    # model untouched, so only the stype it embeds them with differs.
    x_context, x_query = _features(Stype.numerical)
    numerical = cls_model(x_context, target, x_query, recipe=_recipe())

    assert not categorical.allclose(numerical)


@pytest.mark.parametrize("task", ["classification", "regression"])
@pytest.mark.parametrize("estimator_batch_size", [2, None])
def test_estimator_batching(
    task: Literal["classification", "regression"],
    size: Literal["small", "medium", "large"],
    estimator_batch_size: int | None,
) -> None:
    model = _build(task, size)
    x_context, x_query = _features()
    target = _cls_target() if task == "classification" else _reg_target()
    # Match the shuffled features and target categories in both executions.
    expected = model(
        x_context=x_context,
        y_context=target,
        x_query=x_query,
        num_estimators=5,
        generator=torch.Generator().manual_seed(0),
    )

    actual = model(
        x_context=x_context,
        y_context=target,
        x_query=x_query,
        num_estimators=5,
        estimator_batch_size=estimator_batch_size,
        generator=torch.Generator().manual_seed(0),
    )
    assert actual.columns == expected.columns
    assert actual.dtype == expected.dtype
    assert torch.is_inference(actual)
    torch.testing.assert_close(
        actual=actual.numerical,
        expected=expected.numerical,
        atol=1e-4,
        rtol=1e-4,
    )

    model.fit(
        x=x_context,
        y=target,
        num_estimators=5,
        estimator_batch_size=estimator_batch_size,
        generator=torch.Generator().manual_seed(0),
    )
    actual = model.predict(x_query)
    assert actual.columns == expected.columns
    torch.testing.assert_close(
        actual=actual.numerical,
        expected=expected.numerical,
        atol=1e-4,
        rtol=1e-4,
    )


@pytest.mark.parametrize(
    "kv_cache_format", [None, Float8PerHead(), Int8KeyFloat8Value()]
)
def test_fit_predict(
    size: Literal["small", "medium", "large"],
    kv_cache_format: KVCacheFormat | None,
) -> None:
    backend = TorchAttentionBackend()
    backend.kv_cache_format = kv_cache_format
    cls_model = _build("classification", size, attention_backend=backend)
    reg_model = _build("regression", size, attention_backend=backend)
    x_context, x_query = _features()
    for num_classes in (3, 11):
        target = _cls_target(num_classes)
        expected = cls_model(
            x_context=x_context,
            y_context=target,
            x_query=x_query,
            recipe=_recipe(),
            generator=torch.Generator().manual_seed(0),
        )
        cls_model.fit(
            x=x_context,
            y=target,
            recipe=_recipe(),
            generator=torch.Generator().manual_seed(0),
        )
        actual = cls_model.predict(x_query)

        assert actual.size() == (2, num_classes)
        assert actual.allclose(
            expected,
            atol=1e-5 if kv_cache_format is None else 0.05,
        )
        assert actual.columns == expected.columns

    x_context, x_query = _features(Stype.numerical)
    target = _reg_target()
    recipe = _recipe()
    expected = reg_model(x_context, target, x_query, recipe=recipe)
    reg_model.fit(
        x=x_context,
        y=target,
        recipe=recipe,
    )
    actual = reg_model.predict(x_query)

    torch.testing.assert_close(
        actual.numerical,
        expected.numerical,
        atol=1e-4,
        rtol=1e-4 if kv_cache_format is None else 0.02,
    )


@onlyCUDA
@pytest.mark.parametrize("size", ["small", "medium"])
@pytest.mark.parametrize(
    ("kv_cache_format", "attention_backend"),
    [(Float8PerHead(), "fp8_query_scale"), (Int8KeyFloat8Value(), "sage")],
)
def test_fit_predict_quantized_attention_backend(
    size: Literal["small", "medium"],
    kv_cache_format: KVCacheFormat,
    attention_backend: str,
) -> None:
    pytest.importorskip("triton")
    capability = torch.cuda.get_device_capability()
    if capability not in {(8, 9), (9, 0), (12, 0), (12, 1)}:
        pytest.skip(f"{attention_backend!r} does not support this GPU")
    backend = TorchAttentionBackend()
    backend.kv_cache_format = kv_cache_format
    model = _build(
        "regression", size, attention_backend={"icl": backend}
    ).cuda()
    quantized_model = KumoTabular(
        task="regression",
        size=size,
        pretrained=False,
        attention_backend={"icl": attention_backend},
        device="cuda",
    )
    quantized_model.load_state_dict(model.state_dict())
    x = torch.randn(300, 6, device="cuda")
    y = x.sum(dim=-1, keepdim=True)

    model.fit(
        x=x[:200],
        y=y[:200],
        recipe=_recipe(),
    )
    expected = model.predict(x[200:])
    quantized_model.fit(
        x=x[:200],
        y=y[:200],
        recipe=_recipe(),
    )
    actual = quantized_model.predict(x[200:])

    assert not actual.numerical.equal(expected.numerical)
    torch.testing.assert_close(
        actual=actual.numerical,
        expected=expected.numerical,
        atol=0.1,
        rtol=0.02,
    )


@AttentionBackend.register("head_sizes")
class HeadSizes(TorchAttentionBackend):
    head_sizes: ClassVar[set[int]] = set()

    def forward(self, query: Tensor, *args: Any, **kwargs: Any) -> Tensor:
        HeadSizes.head_sizes.add(query.size(-1))
        return super().forward(query, *args, **kwargs)


@pytest.mark.parametrize(
    ("group", "head_sizes"),
    [(None, {32, 64}), ("icl", {64}), ("row_embedding", {32})],
)
def test_attention_backend(
    group: str | None,
    head_sizes: set[int],
) -> None:
    HeadSizes.head_sizes.clear()
    model = KumoTabular(
        task="regression",
        size="small",
        pretrained=False,
        attention_backend="head_sizes"
        if group is None
        else {group: "head_sizes"},
    )
    x_context, x_query = _features(Stype.numerical)
    model(x_context, _reg_target(), x_query, recipe=_recipe())

    assert HeadSizes.head_sizes == head_sizes


def test_attention_backend_unknown_group() -> None:
    with pytest.raises(ValueError, match="Unknown attention layer groups"):
        KumoTabular(
            size="small",
            pretrained=False,
            attention_backend={"icll": "torch"},
        )


def test_missing_values_pass_through_fit_predict(
    size: Literal["small", "medium", "large"],
) -> None:
    model = _build("regression", size)
    x_context = TableTensor.from_tensor(
        torch.tensor(
            [
                [100.0, float("inf")],
                [float("nan"), 201.0],
                [102.0, 202.0],
            ]
        )
    )
    x_query = TableTensor.from_tensor(
        torch.tensor(
            [
                [float("nan"), 203.0],
                [float("inf"), 203.0],
                [104.0, float("-inf")],
            ]
        )
    )
    target = _reg_target()

    direct = model(x_context, target, x_query)
    model.fit(x_context, target)
    cached = model.predict(x_query)

    assert direct.numerical.isfinite().all()
    assert cached.numerical.isfinite().all()
    assert cached.shape == direct.shape
    assert (direct.numerical.diff(dim=-1) >= 0).all()
    assert (cached.numerical.diff(dim=-1) >= 0).all()


@pytest.mark.parametrize("estimator_batch_size", [2, None])
def test_estimator_batching_many_classes(
    estimator_batch_size: int | None,
) -> None:
    # More than 10 classes run through ECOC codebooks drawn per estimator.
    model = _build("classification", "small")
    x_context, x_query = TableTensor.from_tensor(torch.randn(28, 4)).split(
        24, dim=0
    )
    target = TableTensor(
        columns={Stype.categorical: ("target",)},
        categorical=CategoricalTensor(
            code=torch.arange(24).remainder(12).unsqueeze(-1),
            categories=(torch.arange(12),),
        ),
    )

    def forward(size: int | None) -> TableTensor:
        return model(
            x_context=x_context,
            y_context=target,
            x_query=x_query,
            num_estimators=4,
            estimator_batch_size=size,
            generator=torch.Generator().manual_seed(0),
        )

    expected = forward(1)
    actual = forward(estimator_batch_size)
    assert actual.columns == expected.columns
    torch.testing.assert_close(actual.numerical, expected.numerical)

    model.fit(
        x=x_context,
        y=target,
        num_estimators=4,
        estimator_batch_size=estimator_batch_size,
        generator=torch.Generator().manual_seed(0),
    )
    actual = model.predict(x_query)
    assert actual.columns == expected.columns
    torch.testing.assert_close(actual.numerical, expected.numerical)


@pytest.mark.usefixtures("compilation")
@pytest.mark.parametrize("task", ["classification", "regression"])
def test_compile_predict(
    task: Literal["classification", "regression"],
) -> None:
    counter = CompileCounter()
    model = sdm.compile(
        _build(task, "small"),
        backend=counter,
        fullgraph=True,
    )
    code = torch.arange(48, dtype=torch.int32).remainder(3).unsqueeze(-1)
    x = torch.cat(
        [
            TableTensor.from_tensor(torch.randn(48, 4)),
            TableTensor(
                columns={Stype.categorical: ("categorical",)},
                categorical=CategoricalTensor(
                    code=code,
                    categories=(StringTensor.from_list(["a", "b", "c"]),),
                ),
            ),
            TableTensor.from_tensor(
                StringTensor.from_list([["a" * (i % 5)] for i in range(48)]),
                columns=["text"],
            ),
            TableTensor(
                columns={Stype.id: ("string_id", "integer_id")},
                id=ColumnarTensor(
                    (
                        StringTensor.from_list([str(i) for i in range(48)]),
                        torch.arange(48),
                    )
                ),
            ),
        ],
        dim=-1,
    )
    y = torch.randn(40, 1)
    if task == "classification":
        y = TableTensor(
            columns={Stype.categorical: ("target",)},
            categorical=CategoricalTensor.from_tensor(code[:40]),
        )

    # One graph serves fits on 40 and 30 context rows with three and two
    # categories, and queries of any number of rows, including one and none.
    two_categories = cast(TableTensor, x).replace_blocks(
        categorical=CategoricalTensor(
            code=code.remainder(2),
            categories=(StringTensor.from_list(["a", "b"]),),
        ),
    )
    for context in (x[:40], two_categories[:30]):
        model.fit(
            context,
            y[: context.size(-2)],
            num_estimators=4,
            # The seed keeps the order of the columns.
            generator=torch.Generator().manual_seed(0),
        )
        reference = _uncompiled(model)
        for query in (x[40:], x[41:44], x[42:43], x[40:40]):
            torch.testing.assert_close(
                actual=model.predict(query).numerical,
                expected=reference.predict(query).numerical,
                atol=1e-4,
                rtol=1e-4,
            )
    assert counter.frame_count == 1

    # Callbacks see a single row as it is.
    capture = CaptureInputs()
    model.predict(x[42:43], callbacks=[capture])
    assert capture.inputs[0].size(-2) == 1

    # With `dynamic=False`, queries of 8, 3 and 1 rows compile 3 static
    # graphs when unmarked, and 1 graph when query rows are marked dynamic;
    # 0-row queries run uncompiled, and unmarked context rows and estimator
    # batch sizes stay static.
    for mark_rows, graphs in ((False, 3), (True, 1)):
        counter = CompileCounter()
        model = sdm.compile(
            _build(task, "small"),
            dynamic=False,
            backend=counter,
        )
        model.fit(x[:40], y, num_estimators=4, estimator_batch_size=4)
        for query in (x[40:], x[41:44], x[42:43], x[40:40]):
            if mark_rows and query.size(-2) > 0:
                torch._dynamo.mark_dynamic(query, 0)
            model.predict(query)
        assert counter.frame_count == graphs
        if mark_rows:
            model.fit(x[:30], y[:30], num_estimators=4, estimator_batch_size=4)
            query = x[41:44]
            torch._dynamo.mark_dynamic(query, -2)
            model.predict(query)
            assert counter.frame_count == 2
            model.fit(x[:30], y[:30], num_estimators=2, estimator_batch_size=2)
            query = x[41:44]
            torch._dynamo.mark_dynamic(query, 0)
            model.predict(query)
            assert counter.frame_count == 3

    # Marking only context targets makes context rows dynamic while unmarked
    # query batch sizes stay static.
    context_counter = CompileCounter()
    context_model = sdm.compile(
        _build(task, "small"),
        dynamic=False,
        backend=context_counter,
    )
    for context_rows in (40, 30):
        y_context = y[:context_rows].clone()
        torch._dynamo.mark_dynamic(y_context, 0)
        context_model.fit(x[:context_rows], y_context, num_estimators=2)
        context_model.predict(x[41:44])
    assert context_counter.frame_count == 1
    context_model.predict(x[40:])
    assert context_counter.frame_count == 2

    # `dynamic=True` forwards to `torch.compile` and still pads 1-row queries;
    # `disable=True` returns an uncompiled copy.
    counter = CompileCounter()
    dynamic_model = sdm.compile(
        _build(task, "small"),
        dynamic=True,
        backend=counter,
    )
    dynamic_model.fit(x[:40], y, num_estimators=3)
    dynamic_reference = _uncompiled(dynamic_model)
    for query in (x[41:], x[41:44], x[42:43]):
        torch.testing.assert_close(
            actual=dynamic_model.predict(query).numerical,
            expected=dynamic_reference.predict(query).numerical,
            atol=1e-4,
            rtol=1e-4,
        )
    assert counter.frame_count == 1

    base = _build(task, "small")
    disabled_counter = CompileCounter()
    disabled_model = sdm.compile(
        base,
        disable=True,
        backend=disabled_counter,
    )
    assert disabled_model is not base
    disabled_model.fit(x[:40], y, num_estimators=2)
    disabled_model.predict(x[40:])
    assert disabled_counter.frame_count == 0

    with pytest.raises(TypeError, match="Expected a 'Model'"):
        sdm.compile(cast(Any, torch.nn.Linear(2, 2)))
    with pytest.raises(NotImplementedError, match="does not support"):
        sdm.compile(KumoForecast(pretrained=False, device="meta"))


@pytest.mark.usefixtures("compilation")
@pytest.mark.parametrize("task", ["classification", "regression"])
def test_compile_predict_refit(
    task: Literal["classification", "regression"],
) -> None:
    counter = CompileCounter()
    model = sdm.compile(
        _build(task, "small"),
        backend=counter,
        fullgraph=True,
    )
    # Fits on tables with other numbers of rows, other numbers and names of
    # columns, other batches of estimators and, in classification, more
    # classes than the model has outputs (ECOC) share one graph of the model,
    # also when sizes are equal in the first fit, here 2 query rows and 2
    # estimators per batch.
    fits = (
        # (rows, columns, prefix, estimator batch size, classes, query rows)
        (48, 4, "a", 2, 3, 2),
        (36, 6, "b", 3, 3, 8),
        (60, 9, "c", 6, 12, 8),
    )
    for rows, columns, prefix, estimator_batch_size, classes, query in fits:
        code = torch.arange(rows).remainder(classes).unsqueeze(-1)
        x = torch.cat(
            [
                TableTensor.from_tensor(
                    torch.randn(rows, columns),
                    columns=[f"{prefix}{i}" for i in range(columns)],
                ),
                TableTensor(
                    columns={Stype.categorical: (f"{prefix}_categorical",)},
                    categorical=CategoricalTensor.from_tensor(code),
                ),
            ],
            dim=-1,
        )
        context = rows - query
        y = torch.randn(context, 1)
        if task == "classification":
            y = TableTensor(
                columns={Stype.categorical: ("target",)},
                categorical=CategoricalTensor.from_tensor(code[:context]),
            )
        model.fit(
            x[:context],
            y,
            num_estimators=6,
            estimator_batch_size=estimator_batch_size,
        )
        torch.testing.assert_close(
            actual=model.predict(x[context:]).numerical,
            expected=_uncompiled(model).predict(x[context:]).numerical,
            atol=1e-4,
            rtol=1e-4,
        )
    assert counter.frame_count == 1

    # Marking fit and query dimensions with `dynamic=False` also reuses one
    # graph across refits.
    mark_counter = CompileCounter()
    mark_model = sdm.compile(
        _build(task, "small"),
        dynamic=False,
        backend=mark_counter,
        fullgraph=True,
    )
    for rows, columns, prefix, estimator_batch_size, classes, query in fits:
        code = torch.arange(rows).remainder(classes).unsqueeze(-1)
        x = torch.cat(
            [
                TableTensor.from_tensor(
                    torch.randn(rows, columns),
                    columns=[f"{prefix}{i}" for i in range(columns)],
                ),
                TableTensor(
                    columns={Stype.categorical: (f"{prefix}_categorical",)},
                    categorical=CategoricalTensor.from_tensor(code),
                ),
            ],
            dim=-1,
        )
        context = rows - query
        y = torch.randn(context, 1)
        if task == "classification":
            y = TableTensor(
                columns={Stype.categorical: ("target",)},
                categorical=CategoricalTensor.from_tensor(code[:context]),
            )
        x_context = x[:context].unsqueeze(0).expand(6, -1, -1)
        y_context = y.unsqueeze(0).expand(6, -1, -1)
        x_query = x[context:].unsqueeze(0).expand(6, -1, -1)
        torch._dynamo.mark_dynamic(x_context, 0)
        torch._dynamo.mark_dynamic(x_context, 1)
        torch._dynamo.maybe_mark_dynamic(x_context, 2)
        mark_model.fit(
            x_context,
            y_context,
            estimator_batch_size=estimator_batch_size,
        )
        torch._dynamo.mark_dynamic(x_query, 1)
        torch.testing.assert_close(
            actual=mark_model.predict(x_query).numerical,
            expected=_uncompiled(mark_model).predict(x_query).numerical,
            atol=1e-4,
            rtol=1e-4,
        )
    assert mark_counter.frame_count == 1


@pytest.mark.usefixtures("compilation")
def test_compile_predict_gradients() -> None:
    counter = CompileCounter()
    model = sdm.compile(_build("regression", "small"), backend=counter)
    x = torch.randn(48, 4)
    model.fit(x[:40], torch.randn(40, 1), num_estimators=2)
    # Predictions with gradients run uncompiled, and reach the query.
    query = x[40:].clone().requires_grad_()
    model.predict(query).numerical.sum().backward()
    assert query.grad is not None
    assert counter.frame_count == 0


@pytest.mark.usefixtures("compilation")
def test_compile_predict_copies() -> None:
    counter = CompileCounter()
    uncompiled = _build("regression", "small")
    x = torch.randn(48, 4)
    uncompiled.fit(x[:40], torch.randn(40, 1), num_estimators=2)
    model = sdm.compile(uncompiled, backend=counter)
    model.predict(x[40:])
    # Compiling is a runtime choice: the original model, copies and loaded
    # models predict uncompiled.
    for other in (
        uncompiled,
        copy.copy(model),
        copy.deepcopy(model),
        pickle.loads(pickle.dumps(model)),
    ):
        other.predict(x[40:])
        assert other._compiled_models is None
    assert counter.frame_count == 1

    # Dynamic marks from `model` do not leak onto `uncompiled`'s shared cache.
    static_counter = CompileCounter()
    static_model = sdm.compile(
        uncompiled,
        dynamic=False,
        backend=static_counter,
    )
    for query in (x[40:], x[41:44]):
        static_model.predict(query)
    assert static_counter.frame_count == 2
    ref = weakref.ref(static_model)
    del static_model
    assert ref() is None


@pytest.mark.usefixtures("compilation")
def test_compile_default_backend() -> None:
    for kwargs in ({}, {"backend": None}):
        compiled: Any = compile_model(torch.nn.Linear(2, 2), **kwargs)
        assert compiled.get_compiler_config()["allow_buffer_reuse"] is False

    counter = CompileCounter()
    uncompiled = _build("regression", "small")
    x = torch.randn(48, 4)
    uncompiled.fit(x[:40], torch.randn(40, 1), num_estimators=2)

    previous = torch.compiler.get_default_backend()
    torch.compiler.set_default_backend(counter)
    try:
        sdm.compile(uncompiled).predict(x[40:])
        sdm.compile(uncompiled, backend=None).predict(x[40:])
    finally:
        torch.compiler.set_default_backend(previous)
    assert counter.frame_count == 2


@pytest.mark.usefixtures("compilation")
def test_compile_predict_query_categories() -> None:
    def table(colors: list[str]) -> TableTensor:
        df = pd.DataFrame(
            {
                "x": torch.randn(len(colors)).numpy(),
                "color": pd.Categorical(colors),
            }
        )
        return TableTensor.from_pandas(
            df,
            stypes={"x": "numerical", "color": "categorical"},
        )

    counter = CompileCounter()
    model = sdm.compile(
        _build("regression", "small"),
        backend=counter,
        fullgraph=True,
    )
    model.fit(table(["a", "b", "c", "a", "b", "c"]), torch.randn(6, 1))
    # Fits run uncompiled.
    assert counter.frame_count == 0
    reference = _uncompiled(model)
    # Queries share one graph, whichever categories their rows contain,
    # including one that the context does not.
    for colors in (["a", "b", "c", "a"], ["b", "a"], ["c", "d", "c"]):
        query = table(colors)
        torch.testing.assert_close(
            actual=model.predict(query).numerical,
            expected=reference.predict(query).numerical,
            atol=1e-4,
            rtol=1e-4,
        )
    assert counter.frame_count == 1


@pytest.mark.usefixtures("compilation")
def test_compile_predict_category_counts() -> None:
    categories = [str(i) for i in range(60)]

    def table(rows: int) -> TableTensor:
        df = pd.DataFrame(
            {
                "x": torch.randn(rows).numpy(),
                "category": pd.Categorical(
                    categories[:rows],
                    categories=categories,
                ),
            }
        )
        return TableTensor.from_pandas(
            df,
            stypes={"x": "numerical", "category": "categorical"},
        )

    counter = CompileCounter()
    model = sdm.compile(
        _build("regression", "small"),
        backend=counter,
        fullgraph=True,
    )
    # One graph serves fits that count 55 and 52 categories, more than the
    # 50 above which the default recipe adds a count column.
    for rows in (55, 52):
        model.fit(
            table(rows),
            torch.randn(rows, 1),
            # The seed keeps the order of the columns.
            generator=torch.Generator().manual_seed(0),
        )
        query = table(8)
        torch.testing.assert_close(
            actual=model.predict(query).numerical,
            expected=_uncompiled(model).predict(query).numerical,
            atol=1e-4,
            rtol=1e-4,
        )
    assert counter.frame_count == 1


@onlyCUDA
@pytest.mark.usefixtures("compilation")
def test_compile_predict_offloaded_fp8_cache() -> None:
    counter = CompileCounter()
    backend = TorchAttentionBackend()
    backend.kv_cache_format = Float8PerHead()
    model = sdm.compile(
        _build("regression", "small", attention_backend=backend).cuda(),
        backend=counter,
        fullgraph=True,
    )
    x = torch.randn(48, 4, device="cuda")
    # On discrete GPUs, fits of more than one estimator offload the cache to
    # the CPU, and compiled predictions copy it back.
    model.fit(
        x=x[:40],
        y=torch.randn(40, 1, device="cuda"),
        num_estimators=2,
    )

    reference = _uncompiled(model)
    for query in (x[40:], x[41:44]):
        torch.testing.assert_close(
            actual=model.predict(query).numerical,
            expected=reference.predict(query).numerical,
            atol=1e-4,
            rtol=1e-4,
        )
    assert counter.frame_count == 1


@onlyMPS
@pytest.mark.parametrize("task", ["classification", "regression"])
def test_default_recipe_on_mps(
    task: Literal["classification", "regression"],
) -> None:
    model = _build(task, "small").to("mps")
    if task == "classification":
        x_context, x_query = _features()
        target = _cls_target()
    else:
        x_context, x_query = _features(Stype.numerical)
        target = _reg_target()

    x_context, x_query, target = (
        x_context.to("mps"),
        x_query.to("mps"),
        target.to("mps"),
    )

    out1 = model(x_context, target, x_query, num_estimators=4)
    assert out1.device == torch.device("mps", 0)
    assert out1.numerical.isfinite().all()

    model.fit(x_context, target, num_estimators=4)
    out2 = model.predict(x_query)
    assert out2.device == torch.device("mps", 0)
    assert out2.size() == out1.size()
    assert out2.numerical.isfinite().all()
