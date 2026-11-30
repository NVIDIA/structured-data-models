# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from typing import Any, Literal

import pytest
import torch

import sdm
import sdm.processing as sp
from sdm import Recipe, RelatedTables, Stype, TableTensor
from sdm.cache import Cache
from sdm.explain import CaptumExplainer
from sdm.models import ICLModel
from sdm.testing import withCUDA

captum = pytest.importorskip("captum.attr")


class _PolynomialModel(ICLModel):
    supported_feature_stypes = frozenset({Stype.numerical})
    supported_target_stypes = frozenset({Stype.numerical})
    supports_multi_target = False
    supports_context_only_columns = False
    supports_related_tables = False

    def __init__(self) -> None:
        super().__init__()
        self.eval()

    def default_recipe(self) -> Recipe:
        return Recipe(
            features=sp.Standardize().with_state(mean=1.0, scale=2.0),
            output=sp.AverageEstimators(),
        )

    def _forward(
        self,
        x_context: TableTensor | None,
        y_context: TableTensor | None,
        x_query: TableTensor | None,
        x_context_only: TableTensor | None,
        related_context_tables: RelatedTables | None,
        related_query_tables: RelatedTables | None,
        cache: Cache | None,
        generator: torch.Generator | None,
        **kwargs: Any,
    ) -> TableTensor:
        table = x_context if x_query is None else x_query
        assert table is not None
        x = table.numerical
        return TableTensor(
            columns={Stype.numerical: ["score"]},
            numerical=2 * x[..., :1].square() - 3 * x[..., 1:2],
        )


class _InplaceClip(sp.Processor):
    handles_stypes = (Stype.numerical,)
    requires_fit = False

    def _transform(self, table: TableTensor) -> TableTensor:
        return table.replace_blocks(
            numerical=table.numerical.clamp_(-0.25, 0.25)
        )


@withCUDA
@pytest.mark.parametrize("method", ["IntegratedGradients", "FeatureAblation"])
@pytest.mark.parametrize("table_baseline", [False, True])
def test_captum_explainer(
    method: str, table_baseline: bool, device: torch.device
) -> None:
    x = TableTensor.from_tensor(
        torch.tensor([[3.0, 5.0], [5.0, -1.0]], device=device),
        columns=["A", "B"],
    )
    model = _PolynomialModel().to(device)
    model.fit(x, x["A"])
    prediction = model.predict(x)
    explainer = CaptumExplainer(getattr(captum, method))
    assert repr(explainer) == f"CaptumExplainer({method})"

    # The original reference [2, 0] becomes [0.5, -0.5] after standardization.
    baseline: torch.Tensor | TableTensor = torch.tensor(
        [[2.0, 0.0]], device=device
    )
    if table_baseline:
        baseline = TableTensor.from_tensor(baseline, columns=["A", "B"])
    kwargs = (
        {"n_steps": 8, "internal_batch_size": 2}
        if method == ("IntegratedGradients")
        else {"perturbations_per_eval": 2}
    )
    out = explainer(model, x, output="score", baselines=baseline, **kwargs)
    assert isinstance(out, TableTensor)
    assert out.columns == x.columns
    torch.testing.assert_close(
        out.numerical,
        torch.tensor([[1.5, -7.5], [7.5, 1.5]], device=device),
    )
    # Explanations must leave fitted preprocessing and predictions intact.
    torch.testing.assert_close(
        model.predict(x).numerical, prediction.numerical
    )


@withCUDA
@pytest.mark.parametrize("method", ["IntegratedGradients", "FeatureAblation"])
def test_captum_baselines_use_fitted_recipe(
    method: str, device: torch.device
) -> None:
    context = TableTensor.from_tensor(
        torch.tensor([[1.0, 10.0, 7.0], [5.0, 14.0, 7.0]], device=device),
        columns=["A", "B", "constant"],
    )
    x = TableTensor.from_tensor(
        torch.tensor([[5.0, 16.0, 7.0], [7.0, 10.0, 7.0]], device=device),
        columns=context.numerical_columns,
    )
    baseline = TableTensor.from_tensor(
        torch.tensor([[4.0, 11.0, 999.0]], device=device),
        columns=context.numerical_columns,
    )
    model = _PolynomialModel().to(device)
    recipe = model.default_recipe()
    recipe.features = [sp.DropConstantColumns(), sp.Standardize()]
    model.fit(context, context["A"], recipe=recipe)
    prediction = model.predict(x).numerical.clone()

    explainer = CaptumExplainer(getattr(captum, method))
    kwargs = {"n_steps": 8} if method == "IntegratedGradients" else {}
    attrs = explainer(model, x, output="score", baselines=baseline, **kwargs)
    assert isinstance(attrs, TableTensor)
    assert attrs.numerical_columns == ("A", "B")
    torch.testing.assert_close(
        attrs.numerical,
        torch.tensor([[1.5, -7.5], [7.5, 1.5]], device=device),
    )
    torch.testing.assert_close(model.predict(x).numerical, prediction)


def test_captum_convergence_delta() -> None:
    x = torch.tensor([[3.0, 5.0], [5.0, -1.0]])
    model = _PolynomialModel()
    model.fit(x, x[:, :1])
    explainer = CaptumExplainer(captum.IntegratedGradients)
    out, delta = explainer(
        model,
        x,
        output="score",
        baselines=torch.tensor([[2.0, 0.0]]),
        n_steps=8,
        return_convergence_delta=True,
    )
    torch.testing.assert_close(
        out.numerical,
        torch.tensor([[1.5, -7.5], [7.5, 1.5]]),
    )
    torch.testing.assert_close(delta, torch.zeros(2), atol=1e-5, rtol=0)


def test_captum_constructor_options() -> None:
    x = torch.tensor([[3.0, 5.0]])
    model = _PolynomialModel()
    model.fit(x, x[:, :1])
    explainer = CaptumExplainer(
        captum.IntegratedGradients,
        multiply_by_inputs=False,
    )
    assert repr(explainer) == (
        "CaptumExplainer(IntegratedGradients, multiply_by_inputs=False)"
    )
    out = explainer(model, x, output="score", n_steps=8)
    assert isinstance(out, TableTensor)
    torch.testing.assert_close(out.numerical, torch.tensor([[2.0, -3.0]]))


def test_captum_invalid_model() -> None:
    model = _PolynomialModel()
    x = torch.ones(2, 2)
    explainer = CaptumExplainer(captum.FeatureAblation)
    with pytest.raises(RuntimeError, match="not yet fitted"):
        explainer(model, x, output="score")
    model.fit(x, x[:, :1], num_estimators=2)
    with pytest.raises(RuntimeError, match="requires exactly one estimator"):
        explainer(model, x, output="score")


def test_captum_restores_recipe_after_error() -> None:
    model = _PolynomialModel()
    x = torch.tensor([[3.0, 5.0]])
    model.fit(x, x[:, :1])
    prediction = model.predict(x)
    explainer = CaptumExplainer(captum.FeatureAblation)
    with pytest.raises((KeyError, ValueError)):
        explainer(model, x, output="missing")
    torch.testing.assert_close(
        model.predict(x).numerical, prediction.numerical
    )


@withCUDA
@pytest.mark.parametrize(
    "method",
    ["IntegratedGradients", "Saliency", "InputXGradient", "FeatureAblation"],
)
@pytest.mark.parametrize("postprocessing", ["hard", "saturate", "inplace"])
def test_captum_raw_outputs(
    method: str,
    postprocessing: Literal["hard", "saturate", "inplace"],
    device: torch.device,
) -> None:
    x = torch.tensor([[3.0, 5.0], [5.0, -1.0]], device=device)
    model = _PolynomialModel().to(device)
    recipe = model.default_recipe()
    if postprocessing == "inplace":
        recipe.output = [_InplaceClip(), sp.AverageEstimators()]
    else:
        recipe.target = sp.Standardize().with_state(mean=10.0, scale=5.0)
        recipe.output = [
            sp.AverageEstimators(),
            sp.Clip(-0.25, 0.25, method=postprocessing),
        ]
    model.fit(x, x[:, :1], recipe=recipe)
    prediction = model.predict(x).numerical.clone()
    explainer = CaptumExplainer(getattr(captum, method))
    if method == "IntegratedGradients":
        attrs, delta = explainer(
            model,
            x,
            output="score",
            n_steps=8,
            internal_batch_size=2,
            return_convergence_delta=True,
        )
        expected = [[2.0, -6.0], [8.0, 3.0]]
        # Completeness is measured against the raw score.
        torch.testing.assert_close(
            delta, torch.zeros_like(delta), atol=1e-5, rtol=0
        )
    elif method == "FeatureAblation":
        attrs = explainer(model, x, output="score")
        expected = [[2.0, -6.0], [8.0, 3.0]]
    elif method == "Saliency":
        attrs = explainer(model, x, output="score", abs=False)
        expected = [[4.0, -3.0], [8.0, -3.0]]
    else:
        attrs = explainer(model, x, output="score")
        expected = [[4.0, -6.0], [16.0, 3.0]]
    assert isinstance(attrs, TableTensor)
    torch.testing.assert_close(
        attrs.numerical, torch.tensor(expected, device=device)
    )
    torch.testing.assert_close(model.predict(x).numerical, prediction)


@withCUDA
@pytest.mark.parametrize("method", ["IntegratedGradients", "FeatureAblation"])
@pytest.mark.parametrize("output_mode", ["raw", "prediction"])
def test_captum_output_mode(
    method: str,
    output_mode: Literal["raw", "prediction"],
    device: torch.device,
) -> None:
    x = torch.tensor([[3.0, 5.0], [5.0, -1.0]], device=device)
    model = _PolynomialModel().to(device)
    recipe = model.default_recipe()
    recipe.target = sp.Standardize().with_state(mean=10.0, scale=5.0)
    model.fit(x, x[:, :1], recipe=recipe)
    prediction = model.predict(x).numerical.clone()

    explainer = CaptumExplainer(
        getattr(captum, method), output_mode=output_mode
    )
    kwargs = {"n_steps": 8} if method == "IntegratedGradients" else {}
    attrs = explainer(model, x, output="score", **kwargs)
    assert isinstance(attrs, TableTensor)
    expected = torch.tensor([[2.0, -6.0], [8.0, 3.0]], device=device)
    if output_mode == "prediction":
        expected = expected * 5
    torch.testing.assert_close(attrs.numerical, expected)
    torch.testing.assert_close(model.predict(x).numerical, prediction)


@withCUDA
def test_captum_perturbations_explain_processed_outputs(
    device: torch.device,
) -> None:
    x = torch.tensor([[3.0, 5.0], [5.0, -1.0]], device=device)
    model = _PolynomialModel().to(device)
    recipe = model.default_recipe()
    recipe.target = sp.Standardize().with_state(mean=10.0, scale=5.0)
    recipe.output = [sp.AverageEstimators(), sp.Clip(-0.25, 0.25)]
    model.fit(x, x[:, :1], recipe=recipe)

    attrs = CaptumExplainer(captum.FeatureAblation, output_mode="prediction")(
        model, x, output="score"
    )
    assert isinstance(attrs, TableTensor)
    torch.testing.assert_close(
        attrs.numerical,
        torch.tensor([[0.0, -0.5], [0.0, 0.0]], device=device),
    )


@withCUDA
@pytest.mark.parametrize("classification", [False, True])
def test_captum_tabiclv2(classification: bool, device: torch.device) -> None:
    x = TableTensor(
        columns={"numerical": ["A"], "categorical": ["B"]},
        numerical=torch.randn(16, 1, device=device),
        categorical=sdm.CategoricalTensor(
            code=torch.arange(16, device=device).remainder(2).unsqueeze(-1),
            categories=(torch.arange(2, device=device),),
        ),
    )
    model = sdm.models.TabICLv2(pretrained=False, device=device)
    model.fit(x, x["B"] if classification else x["A"])
    output = "0" if classification else "q500"
    prediction = model.predict(x[:2])[output].numerical.squeeze(-1)

    explainer = CaptumExplainer(captum.IntegratedGradients)
    attrs, delta = explainer(
        model,
        x[:2],
        output=output,
        baselines=x[2:3],
        n_steps=4,
        internal_batch_size=2,
        return_convergence_delta=True,
    )
    assert attrs.shape == (2, 2)
    assert attrs.numerical.isfinite().all()
    assert delta.shape == (2,)
    assert delta.isfinite().all()
    torch.testing.assert_close(
        model.predict(x[:2])[output].numerical.squeeze(-1), prediction
    )
