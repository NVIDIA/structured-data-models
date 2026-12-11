# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import copy
import pickle
from collections.abc import Mapping
from typing import Any, ClassVar, Literal, cast

import pandas as pd
import pytest
import torch
from torch import Tensor
from torch._dynamo.testing import CompileCounter

import sdm.processing as sp
from sdm import (
    CategoricalTensor,
    ColumnarTensor,
    EnsembleTable,
    RelatedTables,
    StringTensor,
    Stype,
    TableTensor,
    Task,
)
from sdm.cache import (
    Cache,
    Float8PerHead,
    Float8PerHeadPacked,
    Int8KeyFloat8Value,
    KVCacheEntry,
    KVCacheFormat,
)
from sdm.models import ECOC, Callback, CompilationConfig, KumoTabular
from sdm.models.base import model as base_model
from sdm.models.kumo.tabular import model as tabular_model
from sdm.models.kumo.tabular._layer_staging import stage_layers
from sdm.models.kumo.tabular.block import KumoTabularTransformerBlock
from sdm.nn import LogScale
from sdm.nn.attention import SDPA
from sdm.nn.attention_backend import AttentionBackend, TorchAttentionBackend
from sdm.testing import onlyCUDA, onlyMPS


def _build(
    task: Literal["classification", "regression"],
    size: Literal["small", "medium", "large"],
    compilation_config: CompilationConfig | None = None,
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
        compilation_config=compilation_config,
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
    model = _build(
        task,
        "small",
        compilation_config=CompilationConfig(
            torch_compile_kwargs={"backend": counter, "fullgraph": True}
        ),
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

    # The caller chooses the dynamic dimensions. Queries of 8, 3 and 1 rows
    # compile 3 graphs without dynamic rows, and 1 graph with them.
    for dims, graphs in (((), 3), (("rows",), 1)):
        counter = CompileCounter()
        model = _build(
            task,
            "small",
            compilation_config=CompilationConfig(
                dynamic_dims=dims, torch_compile_kwargs={"backend": counter}
            ),
        )
        model.fit(x[:40], y, num_estimators=4)
        for query in (x[40:], x[41:44], x[42:43]):
            model.predict(query)
        assert counter.frame_count == graphs

    with pytest.raises(ValueError, match="Unknown dynamic dimensions"):
        _build(
            task,
            "small",
            compilation_config=CompilationConfig(dynamic_dims=("estimators",)),
        )


@pytest.mark.usefixtures("compilation")
@pytest.mark.parametrize("task", ["classification", "regression"])
def test_compile_predict_refit(
    task: Literal["classification", "regression"],
) -> None:
    counter = CompileCounter()
    model = _build(
        task,
        "small",
        compilation_config=CompilationConfig(
            torch_compile_kwargs={"backend": counter, "fullgraph": True}
        ),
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


@pytest.mark.usefixtures("compilation")
def test_compile_predict_gradients() -> None:
    counter = CompileCounter()
    model = _build(
        "regression",
        "small",
        compilation_config=CompilationConfig(
            torch_compile_kwargs={"backend": counter}
        ),
    )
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
    model = _build(
        "regression",
        "small",
        compilation_config=CompilationConfig(
            torch_compile_kwargs={"backend": counter}
        ),
    )
    x = torch.randn(48, 4)
    model.fit(x[:40], torch.randn(40, 1), num_estimators=2)
    model.predict(x[40:])
    # Compiling is a runtime choice: copies and loaded models predict
    # uncompiled.
    for copied in (copy.deepcopy(model), pickle.loads(pickle.dumps(model))):
        copied.predict(x[40:])
        assert copied._compiled_models is None
    assert counter.frame_count == 1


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
    model = _build(
        "regression",
        "small",
        compilation_config=CompilationConfig(
            torch_compile_kwargs={"backend": counter, "fullgraph": True}
        ),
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
    model = _build(
        "regression",
        "small",
        compilation_config=CompilationConfig(
            torch_compile_kwargs={"backend": counter, "fullgraph": True}
        ),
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
@pytest.mark.parametrize("cache_format", [Float8PerHead, Float8PerHeadPacked])
def test_compile_predict_offloaded_fp8_cache(
    cache_format: type[Float8PerHead],
) -> None:
    counter = CompileCounter()
    backend = TorchAttentionBackend()
    backend.kv_cache_format = cache_format()
    model = _build(
        "regression",
        "small",
        attention_backend=backend,
        compilation_config=CompilationConfig(
            torch_compile_kwargs={"backend": counter, "fullgraph": True}
        ),
    ).cuda()
    x = torch.randn(88, 4, device="cuda")
    # On discrete GPUs, fits of more than one estimator offload the cache to
    # the CPU, and compiled predictions copy it back.
    for rows in (40, 48, 61):
        model.fit(
            x=x[:rows],
            y=torch.randn(rows, 1, device="cuda"),
            num_estimators=2,
        )

        reference = _uncompiled(model)
        for query in (x[64:72], x[72:75]):
            torch.testing.assert_close(
                actual=model.predict(query).numerical,
                expected=reference.predict(query).numerical,
                atol=1e-4,
                rtol=1e-4,
            )
    assert counter.frame_count == 1


def test_predict_query_batches() -> None:
    model = _build("regression", "small")
    x = torch.randn(76, 4)
    model.fit(x[:40], torch.randn(40, 1), num_estimators=3)
    chunks = x[40:].split(7)
    expected = cast(
        TableTensor,
        torch.cat([model.predict(chunk) for chunk in chunks], dim=-2),
    )
    actual = model.predict(x[40:], query_batch_size=7)
    assert actual.numerical_columns == expected.numerical_columns
    assert torch.equal(actual.numerical, expected.numerical)
    with pytest.raises(ValueError, match="query_batch_size"):
        model.predict(x[40:], query_batch_size=0)


@onlyCUDA
def test_predict_query_batches_reuse_offloaded_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if torch.cuda.get_device_properties().is_integrated:
        pytest.skip("This GPU keeps the cache on-device")
    backend = TorchAttentionBackend()
    backend.kv_cache_format = Float8PerHead()
    model = _build(
        "regression", "small", attention_backend={"icl": backend}
    ).cuda()
    x = torch.randn(97, 4, device="cuda")
    model.fit(
        x[:40],
        torch.randn(40, 1, device="cuda"),
        num_estimators=3,
        estimator_batch_size=1,
    )
    query = TableTensor.from_tensor(x[40:])
    chunks = query.split(6, dim=-2)
    expected = cast(
        TableTensor,
        torch.cat([model.predict(chunk) for chunk in chunks], dim=-2),
    )
    transfer = base_model._transfer
    calls = 0

    def count_transfers(*args: Any, **kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        return transfer(*args, **kwargs)

    monkeypatch.setattr(base_model, "_transfer", count_transfers)
    actual = model.predict(query, query_batch_size=6)
    assert calls == 6  # Three estimator caches across two query windows.
    assert actual.numerical_columns == expected.numerical_columns
    assert torch.equal(actual.numerical, expected.numerical)

    calls = 0
    large_query = torch.randn(1025, 4, device="cuda")
    model.predict(large_query, query_batch_size=600)
    assert calls == 6  # Two batches prepared separately to bound memory.


@onlyCUDA
def test_predict_query_batches_preserve_forward_hook_order() -> None:
    if torch.cuda.get_device_properties().is_integrated:
        pytest.skip("This GPU keeps the cache on-device")
    model = _build("regression", "small").cuda()
    x = torch.randn(42, 3, device="cuda")
    model.fit(x[:32], torch.randn(32, 1, device="cuda"), num_estimators=3)
    calls = 0

    def offset(
        _module: torch.nn.Module, _args: tuple[Any, ...], out: Tensor
    ) -> Tensor:
        nonlocal calls
        calls += 1
        return out + calls

    query = x[32:]
    with model.models[Task.regression].register_forward_hook(offset):
        outputs = [model.predict(chunk).numerical for chunk in query.split(4)]
        calls = 0
        batched = model.predict(query, query_batch_size=4)

    assert torch.equal(batched.numerical, torch.cat(outputs, dim=-2))


@onlyCUDA
def test_predict_query_batches_preserve_attention_dropout_order() -> None:
    if torch.cuda.get_device_properties().is_integrated:
        pytest.skip("This GPU keeps the cache on-device")
    model = _build("regression", "small").cuda()
    x = torch.randn(44, 3, device="cuda")
    model.fit(x[:32], torch.randn(32, 1, device="cuda"), num_estimators=3)
    attention = next(
        module
        for name, module in model.models[Task.regression].named_modules()
        if name.startswith("icl_block.") and isinstance(module, SDPA)
    )
    attention.dropout = 0.5
    attention.train()
    query = x[32:]

    with torch.random.fork_rng(devices=[query.device]):
        torch.manual_seed(1729)
        expected = [model.predict(chunk).numerical for chunk in query.split(4)]
        torch.manual_seed(1729)
        actual = model.predict(query, query_batch_size=4)

    assert torch.equal(actual.numerical, torch.cat(expected, dim=-2))


@onlyCUDA
def test_predict_query_batches_preserve_custom_attention_order() -> None:
    if torch.cuda.get_device_properties().is_integrated:
        pytest.skip("This GPU keeps the cache on-device")

    class SequencedAttention(TorchAttentionBackend):
        def __init__(self) -> None:
            self.calls: list[int] = []

        def forward(self, query: Tensor, *args: Any, **kwargs: Any) -> Tensor:
            self.calls.append(query.size(-3))
            return super().forward(query, *args, **kwargs)

    model = _build("regression", "small").cuda()
    x = torch.randn(42, 3, device="cuda")
    model.fit(x[:32], torch.randn(32, 1, device="cuda"), num_estimators=3)
    backend = SequencedAttention()
    for module in model.models[Task.regression].modules():
        if isinstance(module, SDPA):
            module.backend = backend

    query = x[32:]
    for chunk in query.split(4):
        model.predict(chunk)
    expected = backend.calls.copy()
    backend.calls.clear()

    model.predict(query, query_batch_size=4)
    assert expected
    assert backend.calls == expected


@onlyCUDA
@pytest.mark.parametrize("override", ["model", "backend", "outer"])
def test_predict_query_batches_preserve_forward_override_order(
    override: Literal["model", "backend", "outer"],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if torch.cuda.get_device_properties().is_integrated:
        pytest.skip("This GPU keeps the cache on-device")
    model = _build("regression", "small").cuda()
    x = torch.randn(42, 3, device="cuda")
    model.fit(x[:32], torch.randn(32, 1, device="cuda"), num_estimators=3)
    module = model.models[Task.regression]
    calls: list[int] = []

    if override == "model":
        model_forward = module.forward

        def record_model(*args: Any, **kwargs: Any) -> Tensor:
            value = model_forward(*args, **kwargs)
            calls.append(value.size(-2))
            return value

        monkeypatch.setattr(module, "forward", record_model)
    elif override == "backend":
        backend = TorchAttentionBackend()
        backend_forward = backend.forward

        def record_backend(query: Tensor, *args: Any, **kwargs: Any) -> Tensor:
            calls.append(query.size(-3))
            return backend_forward(query, *args, **kwargs)

        monkeypatch.setattr(backend, "forward", record_backend)
        for part in module.modules():
            if isinstance(part, SDPA):
                monkeypatch.setattr(part, "backend", backend)
    else:
        forward = model._forward

        def record_forward(*args: Any, **kwargs: Any) -> TableTensor:
            value = forward(*args, **kwargs)
            calls.append(value.size(-2))
            return value

        monkeypatch.setattr(model, "_forward", record_forward)

    query = x[32:]
    for chunk in query.split(4):
        model.predict(chunk)
    expected = calls.copy()
    calls.clear()

    model.predict(query, query_batch_size=4)
    assert expected
    assert calls == expected


@onlyCUDA
def test_predict_query_batches_preserve_fitted_recipe_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if torch.cuda.get_device_properties().is_integrated:
        pytest.skip("This GPU keeps the cache on-device")
    model = _build("regression", "small").cuda()
    x = torch.randn(42, 3, device="cuda")
    model.fit(x[:32], torch.randn(32, 1, device="cuda"), num_estimators=3)
    calls: list[str] = []
    recipe = model.recipe
    transform = recipe.features.transform_ensemble

    def record_features(table: EnsembleTable) -> EnsembleTable:
        calls.append("features")
        return transform(table)

    def record_output(table: TableTensor) -> TableTensor:
        calls.append("output")
        return table

    monkeypatch.setattr(recipe.features, "transform_ensemble", record_features)
    recipe.append_output(record_output)
    query = x[32:]
    values = [model.predict(chunk).numerical for chunk in query.split(4)]
    expected = calls.copy()
    calls.clear()

    actual = model.predict(query, query_batch_size=4)
    assert "features" in expected
    assert "output" in expected
    assert calls == expected
    assert torch.equal(actual.numerical, torch.cat(values, dim=-2))


@onlyCUDA
@pytest.mark.parametrize("task", ["classification", "regression"])
@pytest.mark.parametrize("size", ["small", "medium", "large"])
def test_predict_query_batches_stage_packed_layers(
    task: Literal["classification", "regression"],
    size: Literal["small", "medium", "large"],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if torch.cuda.get_device_capability() not in {(10, 3), (10, 7)}:
        pytest.skip("Layer staging is enabled on GB300 and Rubin")
    backend = TorchAttentionBackend()
    backend.kv_cache_format = Float8PerHeadPacked()
    model = _build(task, size, attention_backend={"icl": backend}).cuda()
    x = torch.randn(84, 4, device="cuda")
    y = (
        (torch.arange(64, device="cuda") % 3).unsqueeze(-1)
        if task == "classification"
        else torch.randn(64, 1, device="cuda")
    )
    query = x[64:]
    monkeypatch.setattr(tabular_model, "_LAYER_STAGING_MIN_CONTEXT", 1)
    stage = tabular_model.stage_layers
    calls = 0

    def record(*args: Any, **kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        return stage(*args, **kwargs)

    monkeypatch.setattr(tabular_model, "stage_layers", record)
    for context in (49, 64):
        with torch.autocast("cuda", torch.bfloat16):
            model.fit(
                x[:context],
                y[:context],
                num_estimators=3,
            )
            expected = [model.predict(chunk) for chunk in query.split(7)]
            actual = model.predict(query, query_batch_size=7)
        assert actual.columns == expected[0].columns
        assert torch.equal(
            actual.numerical,
            torch.cat([out.numerical for out in expected], dim=-2),
        )
    assert calls == 6


@onlyCUDA
@pytest.mark.parametrize(
    ("over_capacity", "estimator_batch_size"), [(True, 1), (False, 2)]
)
def test_predict_query_batches_stage_only_supported_caches(
    over_capacity: bool,
    estimator_batch_size: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if torch.cuda.get_device_capability() not in {(10, 3), (10, 7)}:
        pytest.skip("Layer staging is enabled on GB300 and Rubin")
    backend = TorchAttentionBackend()
    backend.kv_cache_format = Float8PerHeadPacked()
    model = _build(
        "classification", "small", attention_backend={"icl": backend}
    ).cuda()
    monkeypatch.setattr(tabular_model, "_LAYER_STAGING_MIN_CONTEXT", 1)
    classes = model.ecoc.max_classes + 2 if over_capacity else 3
    x = torch.randn(84, 4, device="cuda")
    y = (torch.arange(64, device="cuda") % classes).unsqueeze(-1)
    model.fit(
        x[:64],
        y,
        num_estimators=2,
        estimator_batch_size=estimator_batch_size,
    )
    assert model._cache is not None
    cache = cast(Cache, model._cache[0])
    assert ("ecoc_model" in cache) is over_capacity
    assert (
        len(cast(tuple[Any, ...], cache["x_schemas"])) == estimator_batch_size
    )
    query = x[64:]
    assert model._layer_staging_plan(query.device) is None
    expected = [model.predict(chunk) for chunk in query.split(7)]
    actual = model.predict(query, query_batch_size=7)

    assert actual.columns == expected[0].columns
    assert torch.equal(
        actual.numerical,
        torch.cat([out.numerical for out in expected], dim=-2),
    )


@onlyCUDA
@pytest.mark.parametrize("override", ["ecoc", "model", "icl", "outer"])
def test_predict_query_batches_respect_custom_forwards(
    override: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    if torch.cuda.get_device_capability() not in {(10, 3), (10, 7)}:
        pytest.skip("Layer staging is enabled on GB300 and Rubin")
    backend = TorchAttentionBackend()
    backend.kv_cache_format = Float8PerHeadPacked()
    model = _build(
        "classification", "small", attention_backend={"icl": backend}
    ).cuda()
    inner = model.models[Task.classification]

    x = torch.randn(84, 4, device="cuda")
    y = (torch.arange(64, device="cuda") % 3).unsqueeze(-1)
    model.fit(
        x[:64],
        y,
        num_estimators=2,
    )
    monkeypatch.setattr(tabular_model, "_LAYER_STAGING_MIN_CONTEXT", 1)

    if override == "ecoc":

        class CustomECOC(ECOC):
            def forward(self, *args: Any, **kwargs: Any) -> Tensor:
                return _offset_first_column(super().forward(*args, **kwargs))

        model.ecoc = CustomECOC(model.ecoc.max_classes)
    elif override == "outer":
        base_forward = model._forward

        def custom_outer(*args: Any, **kwargs: Any) -> TableTensor:
            output = base_forward(*args, **kwargs)
            return output.replace_blocks(
                numerical=_offset_first_column(output.numerical),
            )

        monkeypatch.setattr(model, "_forward", custom_outer)
    else:
        module = inner if override == "model" else inner.icl_block
        forward = module.forward

        def custom_forward(*args: Any, **kwargs: Any) -> Tensor:
            return _offset_first_column(forward(*args, **kwargs))

        monkeypatch.setattr(module, "forward", custom_forward)

    query = x[64:]
    expected = [model.predict(chunk).numerical for chunk in query.split(7)]
    actual = model.predict(query, query_batch_size=7)
    assert torch.equal(actual.numerical, torch.cat(expected, dim=-2))


def _offset_first_column(value: Tensor) -> Tensor:
    value = value.clone()
    value[..., 0] += 1
    return value


@onlyCUDA
@pytest.mark.parametrize("key_heads", [1, 2])
def test_grouped_packed_query_attention(
    key_heads: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    if torch.cuda.get_device_capability() != (10, 7):
        pytest.skip("Grouped packed query attention is enabled on Rubin")
    block = KumoTabularTransformerBlock(
        channels=128,
        num_heads=2,
        query_scaling=LogScale(num_heads=2, device="cuda"),
        attention_backend="fp8",
        device="cuda",
    ).eval()
    cache_format = Float8PerHeadPacked()
    with torch.inference_mode(), torch.autocast("cuda", torch.bfloat16):
        key = torch.randn(
            4097, key_heads, 64, device="cuda", dtype=torch.bfloat16
        )
        entry = cache_format.quantize(
            KVCacheEntry(key=key, value=torch.randn_like(key))
        )
        chunks = [
            torch.randn(size, 128, device="cuda", dtype=torch.bfloat16)
            for size in (128, 128, 128, 37)
        ]
        expected = []
        for chunk in chunks:
            out = chunk.clone()
            expected.append(
                block(
                    query=out,
                    key_value=entry,
                    out=out,
                )
            )
        observed = [chunk.clone() for chunk in chunks]
        assert block._replay_packed_queries(observed, entry) == 3
        tail = observed[-1]
        observed[-1] = block(query=tail, key_value=entry, out=tail)
        assert all(
            torch.equal(a, b) for a, b in zip(expected, observed, strict=True)
        )

        backend = block.attn.sdpa.backend
        with monkeypatch.context() as configuration:
            configuration.setattr(backend, "use_query_scale", True)
            assert block._replay_packed_queries(chunks, entry) == 0
        supports = backend.supports
        with monkeypatch.context() as configuration:
            configuration.setattr(
                backend,
                "supports",
                lambda *args, **kwargs: supports(*args, **kwargs),
            )
            assert block._replay_packed_queries(chunks, entry) == 0

        forward = block.attn.forward
        monkeypatch.setattr(
            block.attn,
            "forward",
            lambda *args, **kwargs: forward(*args, **kwargs),
        )
        assert block._replay_packed_queries(chunks, entry) == 0


@onlyCUDA
def test_stage_layers_reuses_buffers_after_compute() -> None:
    if torch.version.hip is not None:
        pytest.skip("This test uses CUDA stream delays")
    device = torch.device("cuda:0")
    transfer = torch.cuda.Stream(device)
    streams = [torch.cuda.Stream(device) for _ in range(2)]
    entries = [
        KVCacheEntry(
            key=torch.full((513, 2, 32), float(i), pin_memory=True),
            value=torch.full((513, 2, 32), 10.0 * i, pin_memory=True),
        )
        for i in range(12)
    ]
    results = []
    for stream in streams:
        with (
            torch.cuda.stream(stream),
            stage_layers(entries, device, transfer) as staged,
        ):
            observed = []
            for entry in staged:
                torch.cuda._sleep(200_000)
                key, value = cast(Tensor, entry.key), cast(Tensor, entry.value)
                observed.append((key + value).mean())
            results.append(torch.stack(observed))
    expected = 11.0 * torch.arange(len(entries))
    for stream, result in zip(streams, results, strict=True):
        stream.synchronize()
        assert torch.equal(result.cpu(), expected)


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
