# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Callable
from typing import Any, Literal, cast

import pandas as pd
import pytest
import torch
from torch._dynamo.testing import CompileCounter

import sdm.processing as sp
from sdm import (
    CategoricalTensor,
    ColumnarTensor,
    RelatedTables,
    StringTensor,
    Stype,
    TableTensor,
)
from sdm.models import Callback, KumoTabular
from sdm.models.base.icl import _transform_output
from sdm.nn.attention_backend import FP8AttentionBackend
from sdm.testing import onlyCUDA, onlyMPS


def _build(
    task: Literal["classification", "regression"],
    size: Literal["small", "medium", "large"],
) -> KumoTabular:
    model = KumoTabular(task=task, size=size, pretrained=False)
    # Residual branches are zero-initialized, so an untrained model maps every
    # row onto the same constant. Randomize them to make the prediction depend
    # on the features it is given.
    for parameter in model.parameters():
        if not parameter.any():
            torch.nn.init.normal_(parameter, std=0.02)
    return model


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


@pytest.mark.parametrize("kv_cache_dtype", [None, "fp8_per_head"])
def test_fit_predict(
    cls_model: KumoTabular,
    reg_model: KumoTabular,
    kv_cache_dtype: str | None,
) -> None:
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
            kv_cache_dtype=kv_cache_dtype,
        )
        actual = cls_model.predict(x_query)

        assert actual.size() == (2, num_classes)
        assert actual.allclose(
            expected,
            atol=1e-5 if kv_cache_dtype is None else 0.05,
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
        kv_cache_dtype=kv_cache_dtype,
    )
    actual = reg_model.predict(x_query)

    torch.testing.assert_close(
        actual.numerical,
        expected.numerical,
        atol=1e-4,
        rtol=1e-4 if kv_cache_dtype is None else 0.02,
    )


@onlyCUDA
def test_fit_predict_fp8_attention_backend() -> None:
    pytest.importorskip("triton")
    capability = torch.cuda.get_device_capability()
    if capability not in {(8, 9), (9, 0), (12, 0), (12, 1)}:
        pytest.skip("FP8AttentionBackend does not support this GPU")
    model = _build("regression", "small").cuda()
    x = torch.randn(300, 6, device="cuda")
    y = x.sum(dim=-1, keepdim=True)

    model.fit(
        x=x[:200],
        y=y[:200],
        recipe=_recipe(),
        kv_cache_dtype="fp8_per_head",
    )
    expected = model.predict(x[200:])
    for layer in model.models["regression"].icl_block.layers:
        layer.attn.sdpa.backend = FP8AttentionBackend()
    model.fit(
        x=x[:200],
        y=y[:200],
        recipe=_recipe(),
        kv_cache_dtype="fp8_per_head",
    )
    actual = model.predict(x[200:])

    assert not actual.numerical.equal(expected.numerical)
    torch.testing.assert_close(
        actual=actual.numerical,
        expected=expected.numerical,
        atol=0.1,
        rtol=0.02,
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


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_predict_replaced_steps(
    task: Literal["classification", "regression"],
) -> None:
    model = _build(task, "small")
    x_context, x_query = _features()
    target = _cls_target() if task == "classification" else _reg_target()
    model.fit(x_context, target, recipe=_recipe())
    calls: set[str] = set()

    def record(name: str, step: Callable[..., Any]) -> Callable[..., Any]:
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            calls.add(name)
            return step(*args, **kwargs)

        return wrapper

    actual = model._predict(
        x_query,
        features=record(
            "features",
            lambda processor, table: processor.transform_ensemble(table),
        ),
        models={
            name: record("models", module)
            for name, module in model.models.items()
        },
        output=record("output", _transform_output),
    )

    assert calls == {"features", "models", "output"}
    expected = model.predict(x_query)
    assert actual.columns == expected.columns
    torch.testing.assert_close(actual.numerical, expected.numerical)


@pytest.mark.usefixtures("compilation")
@pytest.mark.parametrize("task", ["classification", "regression"])
def test_compile_predict(
    task: Literal["classification", "regression"],
) -> None:
    model = _build(task, "small")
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

    counter = CompileCounter()
    predict = model._compile_predict(backend=counter, fullgraph=True)
    # Fits on 40 and 30 context rows, with three and two categories and other
    # names and orders of the columns, and queries of any number of rows
    # share graphs: one of the numerical route of the feature processors, one
    # of the processors after the routes, one of the model and, in
    # regression, one of the output step. The route of the single categorical
    # column runs uncompiled.
    two_categories = cast(TableTensor, x).replace_blocks(
        categorical=CategoricalTensor(
            code=code.remainder(2),
            categories=(StringTensor.from_list(["a", "b"]),),
        ),
    )
    renamed = torch.cat(
        [
            TableTensor.from_tensor(x.numerical, columns=["d", "c", "b", "a"]),
            two_categories.select_columns(
                ["categorical", "text", "string_id", "integer_id"]
            ),
        ],
        dim=-1,
    )
    for table, rows in ((x, 40), (renamed, 30)):
        model.fit(table[:rows], y[:rows], num_estimators=4)
        for query in (table[40:], table[41:44], table[42:43], table[40:40]):
            torch.testing.assert_close(
                actual=predict(query).numerical,
                expected=model.predict(query).numerical,
                atol=1e-4,
                rtol=1e-4,
            )
    assert counter.frame_count == (4 if task == "regression" else 3)

    # Callbacks see a single row as it is.
    capture = CaptureInputs()
    predict(renamed[42:43], callbacks=[capture])
    assert capture.inputs[0].size(-2) == 1


@pytest.mark.usefixtures("compilation")
def test_compile_predict_dynamic_dims() -> None:
    model = _build("regression", "small")

    def graphs(
        dynamic_dims: tuple[int, ...],
        fits: tuple[tuple[int, int], ...],  # (columns, estimators of a batch)
        kv_cache_dtype: str | None = None,
    ) -> int:
        counter = CompileCounter()
        predict = model._compile_predict(
            dynamic_dims, backend=counter, fullgraph=True
        )
        for columns, estimator_batch_size in fits:
            x = torch.randn(48, columns)
            model.fit(
                x[:40],
                torch.randn(40, 1),
                num_estimators=4,
                estimator_batch_size=estimator_batch_size,
                kv_cache_dtype=kv_cache_dtype,
            )
            torch.testing.assert_close(
                actual=predict(x[40:]).numerical,
                expected=model.predict(x[40:]).numerical,
                atol=1e-4,
                rtol=1e-4,
            )
        return counter.frame_count

    # Fits on four, six and nine columns share the graph of the model if the
    # columns are dynamic, including the scales of quantized keys and values.
    # Otherwise, each compiles its own.
    columns = ((4, 1), (6, 1), (9, 1))
    assert graphs((-2, -1), columns, "fp8_per_head") == 4
    assert graphs((-2,), columns, "fp8_per_head") == 6

    # So do batches of two, four and three estimators with any dynamic
    # dimension. The remaining batch of one estimator has a graph of its own.
    batches = ((4, 2), (4, 4), (4, 3))
    assert graphs((-1,), batches, "fp8_per_head") == 5
    assert graphs((), batches, "fp8_per_head") == 7

    with pytest.raises(ValueError, match="dynamic_dims"):
        model._compile_predict((-3,))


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

    model = _build("regression", "small")
    model.fit(table(["a", "b", "c", "a", "b", "c"]), torch.randn(6, 1))

    counter = CompileCounter()
    predict = model._compile_predict(backend=counter, fullgraph=True)
    # Queries share one graph of the feature processors, one of the model and
    # one of the output step, whichever categories their rows contain,
    # including one that the context does not.
    for colors in (["a", "b", "c", "a"], ["b", "a"], ["c", "d", "c"]):
        query = table(colors)
        torch.testing.assert_close(
            actual=predict(query).numerical,
            expected=model.predict(query).numerical,
            atol=1e-4,
            rtol=1e-4,
        )
    assert counter.frame_count == 3


@pytest.mark.usefixtures("compilation")
def test_compile_predict_category_counts() -> None:
    categories = [str(i) for i in range(60)]

    def table(rows: int, num_categories: int) -> TableTensor:
        df = pd.DataFrame(
            {
                "x": torch.randn(rows).numpy(),
                "category": pd.Categorical(
                    [categories[i % num_categories] for i in range(rows)],
                    categories=categories,
                ),
            }
        )
        return TableTensor.from_pandas(
            df,
            stypes={"x": "numerical", "category": "categorical"},
        )

    model = _build("regression", "small")
    counter = CompileCounter()
    predict = model._compile_predict(backend=counter, fullgraph=True)
    # Fits that count 55 and 52 categories, more than the 50 above which the
    # default recipe adds a count column, share graphs: one of the categorical
    # route with its count column, one of the processors after the routes,
    # one of the model and one of the output step.
    for num_categories in (55, 52):
        model.fit(table(64, num_categories), torch.randn(64, 1))
        query = table(8, num_categories)
        torch.testing.assert_close(
            actual=predict(query).numerical,
            expected=model.predict(query).numerical,
            atol=1e-4,
            rtol=1e-4,
        )
    assert counter.frame_count == 4


@onlyCUDA
@pytest.mark.usefixtures("compilation")
def test_compile_predict_offloaded_fp8_cache() -> None:
    model = _build("regression", "small").cuda()
    x = torch.randn(48, 4, device="cuda")
    # On discrete GPUs, fits of more than one estimator offload the cache to
    # the CPU, and compiled predictions copy it back.
    model.fit(
        x=x[:40],
        y=torch.randn(40, 1, device="cuda"),
        num_estimators=2,
        kv_cache_dtype="fp8_per_head",
    )

    counter = CompileCounter()
    predict = model._compile_predict(backend=counter, fullgraph=True)
    for query in (x[40:], x[41:44]):
        torch.testing.assert_close(
            actual=predict(query).numerical,
            expected=model.predict(query).numerical,
            atol=1e-4,
            rtol=1e-4,
        )
    assert counter.frame_count == 4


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
