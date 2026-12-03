# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import copy
import pickle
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
    RelatedTables,
    StringTensor,
    Stype,
    TableTensor,
)
from sdm.models import Callback, KumoTabular
from sdm.nn.attention_backend import AttentionBackend, TorchAttentionBackend
from sdm.testing import onlyCUDA, onlyMPS
from sdm.testing.memory import LargestAllocation


def _build(
    task: Literal["classification", "regression"],
    size: Literal["small", "medium", "large"],
    compile: bool | dict[str, Any] = False,
) -> KumoTabular:
    model = KumoTabular(
        task=task, size=size, pretrained=False, compile=compile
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
    "kv_cache_dtype", [None, "fp8_per_head", "int8_key_fp8_value"]
)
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
@pytest.mark.parametrize("size", ["small", "medium"])
@pytest.mark.parametrize(
    ("kv_cache_dtype", "attention_backend"),
    [("fp8_per_head", "fp8"), ("int8_key_fp8_value", "sage")],
)
def test_fit_predict_quantized_attention_backend(
    size: Literal["small", "medium"],
    kv_cache_dtype: str,
    attention_backend: str,
) -> None:
    pytest.importorskip("triton")
    capability = torch.cuda.get_device_capability()
    if capability not in {(8, 9), (9, 0), (12, 0), (12, 1)}:
        pytest.skip(f"{attention_backend!r} does not support this GPU")
    model = _build("regression", size).cuda()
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
        kv_cache_dtype={"icl": kv_cache_dtype},
    )
    expected = model.predict(x[200:])
    quantized_model.fit(
        x=x[:200],
        y=y[:200],
        recipe=_recipe(),
        kv_cache_dtype={"icl": kv_cache_dtype},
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


def _offload_inputs(
    num_classes: int,
) -> tuple[TableTensor, TableTensor, TableTensor]:
    x = torch.randn(31, 4)
    x[[2, 27], [1, 3]] = torch.nan
    x_context, x_query = TableTensor.from_tensor(x).split(24, dim=0)
    if num_classes == 0:
        return x_context, TableTensor.from_tensor(torch.randn(24, 1)), x_query
    target = TableTensor(
        columns={Stype.categorical: ("target",)},
        categorical=CategoricalTensor(
            code=torch.arange(24).remainder(num_classes).unsqueeze(-1),
            categories=(torch.arange(num_classes),),
        ),
    )
    return x_context, target, x_query


# More than 10 classes run through ECOC codebooks.
@pytest.mark.parametrize("num_classes", [0, 3, 12])
def test_offload(num_classes: int, monkeypatch: pytest.MonkeyPatch) -> None:
    # Stream the 24 context and 7 query rows in chunks of 2 rows, keeping 5
    # context rows on the device, with batches of 2 and 1 estimators:
    monkeypatch.setenv("SDM_OFFLOAD_ROWS_PER_CHUNK", "2")
    monkeypatch.setenv("SDM_OFFLOAD_RESIDENT_ROWS", "5")
    model = _build("classification" if num_classes else "regression", "small")
    x_context, target, x_query = _offload_inputs(num_classes)

    def forward(offload: bool) -> TableTensor:
        return model(
            x_context=x_context,
            y_context=target,
            x_query=x_query,
            num_estimators=3,
            estimator_batch_size=2,
            generator=torch.Generator().manual_seed(0),
            offload=offload,
        )

    def fit(offload: bool) -> None:
        model.fit(
            x=x_context,
            y=target,
            num_estimators=3,
            estimator_batch_size=2,
            generator=torch.Generator().manual_seed(0),
            offload=offload,
        )

    expected = forward(offload=False)
    outs = [forward(offload=True)]
    fit(offload=False)
    outs += [model.predict(x_query), model.predict(x_query, offload=True)]
    fit(offload=True)
    outs += [model.predict(x_query), model.predict(x_query, offload=False)]

    for out in outs:
        assert out.columns == expected.columns
        torch.testing.assert_close(
            actual=out.numerical,
            expected=expected.numerical,
            atol=1e-4,
            rtol=1e-4,
        )


@onlyCUDA
@pytest.mark.parametrize("num_classes", [0, 3, 12])
def test_offload_autocast(
    num_classes: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Keep 10 of the 24 context rows on the device and stream the others
    # through pinned host memory:
    monkeypatch.setenv("SDM_OFFLOAD_ROWS_PER_CHUNK", "5")
    monkeypatch.setenv("SDM_OFFLOAD_RESIDENT_ROWS", "10")
    device = torch.device("cuda")
    model = _build(
        "classification" if num_classes else "regression", "small"
    ).to(device)
    x_context, target, x_query = (
        table.to(device) for table in _offload_inputs(num_classes)
    )

    def fit_predict(offload: bool) -> TableTensor:
        with torch.autocast("cuda", dtype=torch.float16):
            model.fit(
                x=x_context,
                y=target,
                num_estimators=2,
                generator=torch.Generator(device).manual_seed(0),
                offload=offload,
            )
            return model.predict(x_query)

    torch.testing.assert_close(
        actual=fit_predict(offload=True).numerical,
        expected=fit_predict(offload=False).numerical,
        atol=1e-2,
        rtol=1e-2,
    )


def test_offload_memory(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SDM_OFFLOAD_ROWS_PER_CHUNK", "2")
    model = _build("regression", "small")
    # The cell tokens of many rows outweigh the other activations:
    x_context, x_query = torch.randn(512, 20).split(256)
    y_context = torch.randn(256, 1)

    def fit(offload: bool) -> None:
        model.fit(
            x=x_context,
            y=y_context,
            num_estimators=2,
            estimator_batch_size=2,
            offload=offload,
        )

    def predict(offload: bool) -> None:
        model.predict(x_query, offload=offload)

    def forward(offload: bool) -> None:
        model(
            x_context=x_context,
            y_context=y_context,
            x_query=x_query,
            num_estimators=2,
            estimator_batch_size=2,
            offload=offload,
        )

    for call in (fit, predict, forward):
        nbytes = []
        for offload in (True, False):
            with LargestAllocation() as allocation:
                call(offload=offload)
            nbytes.append(allocation.nbytes)
        assert nbytes[0] < nbytes[1], call.__name__


@pytest.mark.parametrize(
    "kv_cache_dtype",
    [
        {"row_embedding": "fp8_per_head"},
        {"icl": "fp8_per_head"},
        {"row_embedding": "int8_key_fp8_value"},
        {"icl": "int8_key_fp8_value"},
    ],
)
def test_offload_kv_cache_dtype(
    kv_cache_dtype: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SDM_OFFLOAD_ROWS_PER_CHUNK", "2")
    model = _build("classification", "small")
    x_context, target, x_query = _offload_inputs(num_classes=3)

    def fit(offload: bool) -> None:
        model.fit(
            x=x_context,
            y=target,
            num_estimators=2,
            generator=torch.Generator().manual_seed(0),
            kv_cache_dtype=kv_cache_dtype,
            offload=offload,
        )

    fit(offload=False)
    expected = model.predict(x_query)
    torch.testing.assert_close(
        actual=model.predict(x_query, offload=True).numerical,
        expected=expected.numerical,
        atol=1e-4,
        rtol=1e-4,
    )

    # Quantized keys and values of the in-context learning stage amplify
    # rounding differences of the offloaded row embedding:
    fit(offload=True)
    tol = 1.5e-6 if "row_embedding" in kv_cache_dtype else 2e-4
    torch.testing.assert_close(
        actual=model.predict(x_query).numerical,
        expected=expected.numerical,
        atol=tol,
        rtol=0,
    )


@onlyCUDA
@pytest.mark.parametrize(
    ("kv_cache_dtype", "attention_backend"),
    [("fp8_per_head", "fp8"), ("int8_key_fp8_value", "sage")],
)
def test_offload_quantized_attention_backend(
    kv_cache_dtype: str,
    attention_backend: str,
) -> None:
    pytest.importorskip("triton")
    capability = torch.cuda.get_device_capability()
    if capability not in {(8, 9), (9, 0), (12, 0), (12, 1)}:
        pytest.skip(f"{attention_backend!r} does not support this GPU")
    model = KumoTabular(
        task="regression",
        size="small",
        pretrained=False,
        attention_backend={"icl": attention_backend},
        device="cuda",
    )
    model.load_state_dict(_build("regression", "small").state_dict())
    x = torch.randn(300, 6, device="cuda")
    y = x.sum(dim=-1, keepdim=True)

    def fit_predict(offload: bool) -> Tensor:
        model.fit(
            x=x[:200],
            y=y[:200],
            recipe=_recipe(),
            kv_cache_dtype={"icl": kv_cache_dtype},
            offload=offload,
        )
        return model.predict(x[200:]).numerical

    torch.testing.assert_close(
        actual=fit_predict(offload=True),
        expected=fit_predict(offload=False),
        atol=1e-4,
        rtol=1e-4,
    )


@pytest.mark.usefixtures("compilation")
@pytest.mark.parametrize("num_classes", [0, 12])
def test_compile_predict_offload(num_classes: int) -> None:
    counter = CompileCounter()
    model = _build(
        "classification" if num_classes else "regression",
        "small",
        compile={"backend": counter},
    )
    x_context, target, x_query = _offload_inputs(num_classes)
    model.fit(x_context, target, num_estimators=2, offload=True)
    # Offloaded predictions run uncompiled.
    out = model.predict(x_query)
    assert counter.frame_count == 0
    expected = _uncompiled(model).predict(x_query, offload=False)
    torch.testing.assert_close(
        actual=out.numerical,
        expected=expected.numerical,
        atol=1e-4,
        rtol=1e-4,
    )


@pytest.mark.usefixtures("compilation")
def test_compile_predict_after_offloaded_fit() -> None:
    counter = CompileCounter()
    model = _build("regression", "small", compile={"backend": counter})
    # Predictions without offloading after offloaded fits on tables with other
    # numbers of rows and columns share one graph of the model.
    for rows, columns in ((40, 4), (30, 6)):
        x = torch.randn(rows + 8, columns)
        model.fit(
            x[:rows], torch.randn(rows, 1), num_estimators=2, offload=True
        )
        torch.testing.assert_close(
            actual=model.predict(x[rows:], offload=False).numerical,
            expected=_uncompiled(model)
            .predict(x[rows:], offload=False)
            .numerical,
            atol=1e-4,
            rtol=1e-4,
        )
    assert counter.frame_count == 1


@pytest.mark.usefixtures("compilation")
@pytest.mark.parametrize("task", ["classification", "regression"])
def test_compile_predict(
    task: Literal["classification", "regression"],
) -> None:
    counter = CompileCounter()
    model = _build(
        task, "small", compile={"backend": counter, "fullgraph": True}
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
    for dims, graphs in (((), 3), ((-2,), 1)):
        counter = CompileCounter()
        model = _build(
            task,
            "small",
            compile={"backend": counter, "dynamic_dims": dims},
        )
        model.fit(x[:40], y, num_estimators=4)
        for query in (x[40:], x[41:44], x[42:43]):
            model.predict(query)
        assert counter.frame_count == graphs


@pytest.mark.usefixtures("compilation")
@pytest.mark.parametrize("task", ["classification", "regression"])
def test_compile_predict_refit(
    task: Literal["classification", "regression"],
) -> None:
    counter = CompileCounter()
    model = _build(
        task, "small", compile={"backend": counter, "fullgraph": True}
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
    model = _build("regression", "small", compile={"backend": counter})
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
    model = _build("regression", "small", compile={"backend": counter})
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
        compile={"backend": counter, "fullgraph": True},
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
        compile={"backend": counter, "fullgraph": True},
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
    model = _build(
        "regression",
        "small",
        compile={"backend": counter, "fullgraph": True},
    ).cuda()
    x = torch.randn(48, 4, device="cuda")
    # On discrete GPUs, fits of more than one estimator offload the cache to
    # the CPU, and compiled predictions copy it back.
    model.fit(
        x=x[:40],
        y=torch.randn(40, 1, device="cuda"),
        num_estimators=2,
        kv_cache_dtype="fp8_per_head",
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
