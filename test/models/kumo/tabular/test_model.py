# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Mapping
from typing import Any, ClassVar, Literal

import pytest
import torch
from torch import Tensor

import sdm.processing as sp
from sdm import (
    CategoricalTensor,
    RelatedTables,
    Stype,
    TableTensor,
)
from sdm.cache import Float8PerHead, Int8KeyFloat8Value, KVCacheFormat
from sdm.models import Callback, KumoTabular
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

    def forward(
        self, query: Tensor, *args: Any, **kwargs: Any
    ) -> Tensor | tuple[Tensor, Tensor]:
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
    device: torch.device,
) -> tuple[TableTensor, TableTensor, TableTensor]:
    x = torch.randn(31, 4, device=device)
    x[[2, 27], [1, 3]] = torch.nan
    x_context, x_query = TableTensor.from_tensor(x).split(24, dim=0)
    if num_classes == 0:
        y = torch.randn(24, 1, device=device)
        return x_context, TableTensor.from_tensor(y), x_query
    target = TableTensor(
        columns={Stype.categorical: ("target",)},
        categorical=CategoricalTensor(
            code=torch.arange(24, device=device)
            .remainder(num_classes)
            .unsqueeze(-1),
            categories=(torch.arange(num_classes, device=device),),
        ),
    )
    return x_context, target, x_query


def _fit_predict(
    model: KumoTabular,
    inputs: tuple[TableTensor, TableTensor, TableTensor],
    offload: Literal["cpu"] | None,
) -> TableTensor:
    x_context, target, x_query = inputs
    model.fit(
        x=x_context,
        y=target,
        num_estimators=3,
        estimator_batch_size=2,
        generator=torch.Generator(x_query.device).manual_seed(0),
        offload=offload,
    )
    return model.predict(x_query)


def _forward(
    model: KumoTabular,
    inputs: tuple[TableTensor, TableTensor, TableTensor],
    offload: Literal["cpu"] | None,
) -> TableTensor:
    x_context, target, x_query = inputs
    return model(
        x_context=x_context,
        y_context=target,
        x_query=x_query,
        num_estimators=3,
        estimator_batch_size=2,
        generator=torch.Generator(x_query.device).manual_seed(0),
        offload=offload,
    )


@onlyCUDA
@pytest.mark.parametrize("num_classes", [0, 12])
def test_offload(
    num_classes: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SDM_OFFLOAD_ROWS_PER_CHUNK", "2")
    device = torch.device("cuda", torch.cuda.current_device())
    task = "classification" if num_classes else "regression"
    model = _build(task, "small").to(device)
    inputs = _offload_inputs(num_classes, device=device)

    for run in (_fit_predict, _forward):
        expected = run(model, inputs, offload=None)
        actual = run(model, inputs, offload="cpu")
        assert actual.columns == expected.columns
        torch.testing.assert_close(
            actual=actual.numerical,
            expected=expected.numerical,
            atol=1e-4,
            rtol=1e-4,
        )


@onlyCUDA
def test_offload_empty_context() -> None:
    model = _build("regression", "small").cuda()
    x = torch.empty(0, 4, device="cuda")
    y = torch.empty(0, 1, device="cuda")
    query = torch.randn(5, 4, device="cuda")
    recipe = sp.Recipe()

    expected = model(x, y, query, recipe=recipe)
    actual = model(x, y, query, recipe=recipe, offload="cpu")
    torch.testing.assert_close(actual.numerical, expected.numerical)

    model.fit(x, y, recipe=recipe, offload="cpu")
    prediction = model.predict(query)
    torch.testing.assert_close(prediction.numerical, expected.numerical)


@onlyCUDA
def test_offload_input_gradients() -> None:
    model = _build("regression", "small").cuda()
    x = torch.randn(8, 4, device="cuda")
    y = torch.randn(8, 1, device="cuda")
    query = torch.randn(5, 4, device="cuda", requires_grad=True)

    with pytest.raises(RuntimeError, match="disabled gradients"):
        model(x, y, query, recipe=sp.Recipe(), offload="cpu")


@onlyCUDA
def test_offload_autocast(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SDM_OFFLOAD_ROWS_PER_CHUNK", raising=False)
    monkeypatch.setenv("SDM_CHUNK_MEMORY_FRACTION", "1e-9")
    device = torch.device("cuda", torch.cuda.current_device())
    model = _build("classification", "small").to(device)
    inputs = _offload_inputs(num_classes=12, device=device)

    for run in (_fit_predict, _forward):
        with torch.autocast("cuda", dtype=torch.float16):
            expected = run(model, inputs, offload=None)
            actual = run(model, inputs, offload="cpu")
        torch.testing.assert_close(
            actual=actual.numerical,
            expected=expected.numerical,
            atol=1e-2,
            rtol=1e-2,
        )


@onlyCUDA
def test_fit_offload_kv_cache_format(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SDM_OFFLOAD_ROWS_PER_CHUNK", "2")
    device = torch.device("cuda", torch.cuda.current_device())
    backend = TorchAttentionBackend()
    backend.kv_cache_format = Float8PerHead()
    model = _build(
        "classification", "small", attention_backend={"row_embedding": backend}
    ).to(device)
    inputs = _offload_inputs(num_classes=3, device=device)

    torch.testing.assert_close(
        actual=_fit_predict(model, inputs, offload="cpu").numerical,
        expected=_fit_predict(model, inputs, offload=None).numerical,
        atol=2e-4,
        rtol=2e-4,
    )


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
