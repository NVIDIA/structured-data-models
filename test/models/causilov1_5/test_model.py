# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import functools
import math
import pickle
from typing import Literal, cast

import pytest
import torch
from torch import Tensor
from torch.nn import Embedding

from sdm import CategoricalTensor, Stype, TableTensor
from sdm.cache import Cache
from sdm.models import CausiloV1_5
from sdm.models.causilov1_5 import model as causilo_module
from sdm.models.causilov1_5.model import _CausiloV1_5
from sdm.testing import withCUDA


def _distinct_values(*shape: int, offset: float, scale: float = 1.0) -> Tensor:
    # Distinct, mixed-sign values, as in the upstream reference scripts.
    values = torch.arange(math.prod(shape)) * 0.37 + offset
    return values.sin().reshape(shape) * scale


def _fill_parameters(
    module: torch.nn.Module,
    spec: dict[str, tuple[float, float]],
) -> None:
    # Every parameter from `{name: (offset, scale)}`; all must be listed.
    params = dict(module.named_parameters())
    assert params.keys() == spec.keys()
    with torch.no_grad():
        for name, (offset, scale) in spec.items():
            param = params[name]
            param.copy_(
                _distinct_values(*param.size(), offset=offset, scale=scale)
            )


def _block_spec(
    prefix: str,
    base: float,
    query_scaling: bool,
    mlp: bool,
) -> dict[str, tuple[float, float]]:
    # Weights of one `CausiloV1_5TransformerBlock`, offsets from `base`, as for
    # an upstream `AttentionLayer` in the reference.
    spec = {
        "attn.qkv_lin.weight": (0.0, 0.5),
        "attn.qkv_lin.bias": (0.1, 0.1),
        "attn.out_lin.weight": (0.2, 0.4),
        "attn.out_lin.bias": (0.3, 0.1),
        "query_norm.weight": (0.4, 1.0),
    }
    if query_scaling:
        spec |= {
            "attn.query_scaling.scale.0.weight": (0.5, 0.5),
            "attn.query_scaling.scale.0.bias": (0.6, 0.3),
            "attn.query_scaling.scale.2.weight": (0.7, 0.05),
            "attn.query_scaling.scale.2.bias": (0.8, 0.1),
            "attn.query_scaling.gate.0.weight": (0.9, 0.4),
            "attn.query_scaling.gate.0.bias": (1.0, 0.2),
            "attn.query_scaling.gate.2.weight": (1.1, 0.05),
            "attn.query_scaling.gate.2.bias": (1.2, 0.05),
        }
    if mlp:
        spec |= {
            "mlp.1.up_lin.weight": (1.3, 0.4),
            "mlp.1.up_lin.bias": (1.4, 0.1),
            "mlp.1.gate_lin.weight": (1.5, 0.4),
            "mlp.1.gate_lin.bias": (1.6, 0.1),
            "mlp.1.down_lin.weight": (1.7, 0.3),
            "mlp.1.down_lin.bias": (1.8, 0.1),
            "mlp.0.weight": (1.9, 1.0),
        }
    return {
        prefix + name: (base + offset, scale)
        for name, (offset, scale) in spec.items()
    }


def _model(num_classes: int, device: torch.device) -> _CausiloV1_5:
    # Four channels and two layers per stage, two heads everywhere, seven
    # inducing points, four readout tokens and three quantiles in regression.
    module = _CausiloV1_5(
        num_classes=num_classes,
        num_quantiles=0 if num_classes else 3,
        channels=4,
        num_embedding_layers=2,
        num_embedding_col_heads=2,
        num_embedding_row_heads=2,
        num_inducing_points=7,
        num_frequencies=16,
        num_rank_frequencies=4,
        num_readout_tokens=4,
        num_icl_layers=2,
        num_icl_heads=2,
        device=device,
    )
    spec = {
        "row_embedding.cell_embedding.freq": (0.1, 0.3),
        "row_embedding.cell_embedding.rank_freq": (0.2, 0.8),
        "row_embedding.cell_embedding.lin.weight": (0.3, 0.3),
        "row_embedding.cell_embedding.lin.bias": (0.4, 0.1),
        "row_embedding.cell_embedding.nan_lin.weight": (0.5, 0.5),
        "row_embedding.readout_token": (0.8, 1.0),
        "row_embedding.norm.weight": (0.9, 1.0),
        "icl_block.norm.weight": (0.8, 1.0),
        "icl_block.head.0.weight": (0.9, 0.4),
        "icl_block.head.0.bias": (1.0, 0.1),
        "icl_block.head.2.weight": (1.1, 0.4),
        "icl_block.head.2.bias": (1.2, 0.1),
    }
    # Target embeddings of the row embedding and the ICL block.
    y_specs = {"row_embedding": (0.5, 4), "icl_block": (2.0, 16)}
    for name, (scale, _) in y_specs.items():
        if num_classes:
            spec[f"{name}.y_emb.weight"] = (0.6, scale)  # Overwritten below.
        else:
            spec |= {
                f"{name}.y_lin.weight": (0.6, scale),
                f"{name}.y_lin.bias": (0.7, 0.1),
            }
    for i in range(2):
        base = 1.0 + 10 * i
        col = f"row_embedding.col_blocks.{i}."
        row = f"row_embedding.row_blocks.{i}."
        spec[f"{col}inducing_points"] = (base, 1.0)
        spec |= _block_spec(f"{col}inducing_block.", base + 0.05, True, True)
        spec |= _block_spec(f"{col}output_block.", base + 2.05, False, True)
        spec |= _block_spec(f"{row}gather.", base + 4.05, True, False)
        spec |= _block_spec(f"{row}broadcast.", base + 6.05, True, False)
        spec |= {
            f"{row}{name}": value
            for name, value in _block_spec(
                "", base + 8.05, False, True
            ).items()
            if name.startswith("mlp.")
        }
        spec |= _block_spec(f"icl_block.layers.{i}.", 2.0 + 10 * i, True, True)
    _fill_parameters(module, spec)
    if num_classes:
        # Upstream embeds one-hot classes with a linear layer; the embedding's
        # rows are that layer's weight columns plus its bias.
        for name, (scale, channels) in y_specs.items():
            weight = _distinct_values(
                channels, num_classes, offset=0.6, scale=scale
            )
            bias = _distinct_values(channels, offset=0.7, scale=0.1)
            y_emb = cast(Embedding, module.get_submodule(f"{name}.y_emb"))
            with torch.no_grad():
                y_emb.weight.copy_(weight.T + bias)
    return module


def _table(device: torch.device) -> Tensor:
    # The first three rows are context; NaN in context and query rows.
    nan = math.nan
    return torch.tensor(
        [
            [0.7, nan, 1.9],
            [-1.3, 0.2, -0.4],
            [0.7, -0.6, 0.3],
            [2.4, -0.6, nan],
            [-0.2, 1.1, -0.4],
        ],
        device=device,
    )


def _check_call_modes(
    module: _CausiloV1_5,
    x: Tensor,
    y: Tensor,
    out: Tensor,
) -> None:
    for grad in (True, False):
        with torch.set_grad_enabled(grad):
            # Uncached, with leading axes.
            batched = module(x.expand(2, -1, -1), y.expand(2, -1))
            torch.testing.assert_close(batched, out.expand(2, -1, -1))

            # Record the context in `fit`, then replay it in `predict`.
            cache = Cache()
            recorded = module(x[:3], y, cache=cache)
            assert recorded.size() == (0, out.size(-1))
            replayed = module(x[3:], y[:0], cache=cache.freeze())
            torch.testing.assert_close(replayed, out)


@withCUDA
def test_model_classification(device: torch.device) -> None:
    # Reference: `causilo.v1_5.execution.runner.ModelRunner._predict_direct`
    # on a classifier with these dimensions.
    module = _model(num_classes=10, device=device)
    x = _table(device)
    y = torch.tensor([2, 0, 7], device=device)

    out = module(x, y)

    expected = torch.tensor(
        [
            [
                -0.28015032,
                0.50250834,
                1.0684389,
                1.1294564,
                0.64760536,
                -0.14471422,
                -0.86060017,
                -1.1521913,
                -0.88444674,
                -0.20166788,
            ],
            [
                -0.21523169,
                0.42553252,
                0.88842732,
                0.93728286,
                0.54028302,
                -0.11300696,
                -0.70586967,
                -0.95254886,
                -0.74067575,
                -0.18634683,
            ],
        ]
    )
    torch.testing.assert_close(out, expected.to(device))
    _check_call_modes(module, x, y, out)


@withCUDA
def test_model_regression(device: torch.device) -> None:
    # Reference: `causilo.v1_5.execution.runner.ModelRunner._predict_direct`
    # on a regressor with these dimensions.
    module = _model(num_classes=0, device=device)
    x = _table(device)
    y = torch.tensor([0.3, -1.1, 0.8], device=device)

    out = module(x, y)

    expected = torch.tensor(
        [
            [-0.22031334, 0.31027386, 0.72117651],
            [-0.14559561, 0.34402132, 0.69691741],
        ]
    )
    torch.testing.assert_close(out, expected.to(device))
    _check_call_modes(module, x, y, out)


@pytest.fixture
def tiny_core(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        causilo_module,
        "_CausiloV1_5",
        functools.partial(
            causilo_module._CausiloV1_5,
            channels=8,
            num_embedding_layers=1,
            num_embedding_col_heads=2,
            num_embedding_row_heads=2,
            num_inducing_points=3,
            num_icl_layers=2,
            num_icl_heads=2,
        ),
    )


@withCUDA
@pytest.mark.usefixtures("tiny_core")
@pytest.mark.parametrize("dtype", [torch.int64, torch.float32])
@pytest.mark.parametrize("estimator_batch_size", [1, 2, None])
def test_forward(
    device: torch.device,
    dtype: torch.dtype,
    estimator_batch_size: int | None,
) -> None:
    model = CausiloV1_5(
        task="regression" if dtype.is_floating_point else "classification",
        pretrained=False,
        device=device,
    )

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
        y_context = torch.tensor([[20], [7], [100], [7], [20]], device=device)

    out = model(
        x_context=x_context,
        y_context=y_context,
        x_query=x_query,
        num_estimators=3,
        generator=torch.Generator(device=device).manual_seed(0),
    )
    assert out.dtype == x_context.dtype
    assert out.device == device
    assert torch.is_inference(out)
    assert out.numerical.isfinite().all()
    if dtype.is_floating_point:
        assert out.numerical_columns == tuple(
            f"q{i:03d}" for i in range(1, 1000)
        )
        assert out.size() == (3, 999)
        assert (out.numerical.diff(dim=-1) >= 0).all()
    else:
        assert out.numerical_columns == ("7", "20", "100")
        assert out.size() == (3, 3)
        assert (out.numerical >= 0).all()
        torch.testing.assert_close(
            out.numerical.sum(dim=-1), torch.ones(3, device=device)
        )

    batched = model(
        x_context=x_context,
        y_context=y_context,
        x_query=x_query,
        num_estimators=3,
        estimator_batch_size=estimator_batch_size,
        generator=torch.Generator(device=device).manual_seed(0),
    )
    assert batched.allclose(out, atol=1e-4, rtol=1e-4)

    model.fit(
        x=x_context,
        y=y_context,
        num_estimators=3,
        estimator_batch_size=estimator_batch_size,
        generator=torch.Generator(device=device).manual_seed(0),
    )
    assert model._cache is not None
    assert model._cache.size() > 0
    assert model.predict(x_query).allclose(out, atol=1e-4, rtol=1e-4)
    model.clear()


@pytest.mark.usefixtures("tiny_core")
def test_fitted_model_pickle_round_trip(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = CausiloV1_5(task="classification", pretrained=False)
    # Pickle resolves the core class by its module-level name.
    monkeypatch.setattr(causilo_module, "_CausiloV1_5", _CausiloV1_5)
    x_context = torch.tensor([[1.0], [2.0], [4.0]])
    y_context = torch.tensor([[7], [20], [7]])
    x_query = torch.tensor([[2.5], [3.5]])
    model.fit(x_context, y_context, num_estimators=2)
    expected = model.predict(x_query)

    restored = pickle.loads(pickle.dumps(model))

    actual = restored.predict(x_query)
    assert actual.columns == expected.columns
    torch.testing.assert_close(actual.numerical, expected.numerical)


@pytest.mark.usefixtures("tiny_core")
@pytest.mark.parametrize("estimator_batch_size", [1, 2, None])
@pytest.mark.parametrize("num_classes", [10, 11])
def test_forward_near_class_limit(
    estimator_batch_size: int | None, num_classes: int
) -> None:
    # More than 10 classes run through ECOC codebooks drawn per estimator.
    model = CausiloV1_5(task="classification", pretrained=False)
    context_rows = 2 * num_classes
    x_context, x_query = TableTensor.from_tensor(
        torch.randn(context_rows + 4, 4)
    ).split((context_rows, 4), dim=0)
    target = TableTensor(
        columns={Stype.categorical: ("target",)},
        categorical=CategoricalTensor(
            code=torch.arange(context_rows)
            .remainder(num_classes)
            .unsqueeze(-1),
            categories=(torch.arange(num_classes),),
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
    assert expected.numerical_columns == tuple(map(str, range(num_classes)))
    assert expected.size() == (4, num_classes)
    torch.testing.assert_close(expected.numerical.sum(dim=-1), torch.ones(4))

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


@pytest.mark.usefixtures("tiny_core")
@pytest.mark.parametrize("task", ["classification", "regression"])
def test_nonfinite_features_and_context_constant_column(
    task: Literal["classification", "regression"],
) -> None:
    model = CausiloV1_5(task=task, pretrained=False)
    x_context = torch.tensor(
        [
            [torch.nan, -2.0, 1.0],
            [0.4, torch.inf, 1.0],
            [1.0, -torch.inf, 1.0],
            [-0.5, 2.0, 1.0],
        ]
    )
    x_query = torch.tensor(
        [[torch.inf, torch.nan, 20.0], [torch.nan, -torch.inf, -10.0]]
    )
    y_context = (
        torch.tensor([[2], [9], [2], [9]])
        if task == "classification"
        else torch.tensor([[0.3], [-1.1], [0.8], [1.4]])
    )

    # A column that is constant in the context has no effect, even when
    # it varies at prediction time.
    expected = model(
        x_context[:, :2], y_context, x_query[:, :2], num_estimators=1
    )
    actual = model(x_context, y_context, x_query, num_estimators=1)
    assert actual.numerical.isfinite().all()
    assert actual.columns == expected.columns
    torch.testing.assert_close(actual.numerical, expected.numerical)

    model.fit(x_context, y_context, num_estimators=1)
    cached = model.predict(x_query)
    assert cached.columns == actual.columns
    torch.testing.assert_close(cached.numerical, actual.numerical)


@pytest.mark.usefixtures("tiny_core")
@pytest.mark.parametrize("task", ["classification", "regression"])
def test_single_context_and_query_row(
    task: Literal["classification", "regression"],
) -> None:
    model = CausiloV1_5(task=task, pretrained=False)
    x_context = torch.tensor([[1.0, -2.0]])
    x_query = torch.tensor([[0.3, 0.5]])
    y_context = torch.tensor([[9 if task == "classification" else 0.4]])
    out = model(x_context, y_context, x_query, num_estimators=1)
    assert out.numerical.isfinite().all()
    if task == "classification":
        assert out.numerical_columns == ("9",)
        torch.testing.assert_close(out.numerical, torch.ones(1, 1))
    else:
        assert out.size() == (1, 999)

    model.fit(x_context, y_context, num_estimators=1)
    cached = model.predict(x_query)
    assert cached.columns == out.columns
    torch.testing.assert_close(cached.numerical, out.numerical)
