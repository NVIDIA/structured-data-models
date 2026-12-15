# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from typing import Literal

import numpy as np
import pytest
import torch

import sdm
from sdm.explain import RecontextualizedShapleyExplainer, ShapleyExplainer
from sdm.testing import withCUDA


@withCUDA
@pytest.mark.parametrize("dtype", [torch.int64, torch.float32])
@pytest.mark.parametrize("imputer", ["marginal", "baseline", "missing"])
@pytest.mark.parametrize("space", ["preprocessed", "raw"])
def test_shapley_explainer(
    space: Literal["preprocessed", "raw"],
    imputer: str,
    dtype: torch.dtype,
    device: torch.device,
) -> None:
    pytest.importorskip("shapiq")
    if space == "preprocessed" and imputer == "missing":
        pytest.skip("imputer='missing' requires space='raw'")

    x = sdm.TableTensor(
        columns={"numerical": ["A"], "categorical": ["B"]},
        numerical=torch.randn(32, 1, device=device),
        categorical=sdm.CategoricalTensor(
            code=torch.randint(0, 2, (32, 1), device=device),
            categories=(torch.arange(2, device=device),),
        ),
    )
    y = x["A"] if dtype.is_floating_point else x["B"]

    model = sdm.models.TabICLv2(pretrained=False, device=device)
    model.fit(x, y, num_estimators=1 if space == "preprocessed" else 2)

    output = "q500" if dtype.is_floating_point else "0"
    prediction = model.predict(x[:2])[output].numerical.squeeze(-1).cpu()

    explainer = ShapleyExplainer(space=space, imputer=imputer)
    assert repr(explainer) == (
        f"ShapleyExplainer(space={space!r}, imputer={imputer!r})"
    )

    out = explainer(
        model,
        x[:2],
        output=output,
        background=x[:4],
        budget=4,
    )
    assert len(out) == 2
    for value, expected in zip(out, prediction):
        names = value.feature_names  # type: ignore
        assert sorted(names) == ["A", "B"]
        if space == "raw":
            assert names == ("A", "B")
        attributions = value.get_n_order_values(1)
        assert attributions.shape == (2,)
        assert np.isfinite(attributions).all()
        np.testing.assert_allclose(
            attributions.sum() + value.baseline_value,
            expected.numpy(),
            atol=1e-5,
        )


def test_shapley_explainer_preprocessed_requires_one_estimator() -> None:
    pytest.importorskip("shapiq")

    x = sdm.TableTensor.from_tensor(torch.randn(16, 2), columns=["A", "B"])
    model = sdm.models.TabICLv2(pretrained=False)
    model.fit(x, x["A"], num_estimators=2)

    with pytest.raises(RuntimeError, match="exactly one estimator"):
        ShapleyExplainer()(model, x[:1], output="q500", background=x, budget=4)


def test_shapley_explainer_missing_requires_raw_space() -> None:
    pytest.importorskip("shapiq")

    x = sdm.TableTensor.from_tensor(torch.randn(16, 2), columns=["A", "B"])
    model = sdm.models.TabICLv2(pretrained=False)
    model.fit(x, x["A"], num_estimators=1)

    with pytest.raises(ValueError, match="requires space='raw'"):
        ShapleyExplainer(imputer="missing")(
            model,
            x[:1],
            output="q500",
            budget=4,
        )


def test_shapley_explainer_raw_requires_shared_categories() -> None:
    pytest.importorskip("shapiq")

    def table(categories: list[int]) -> sdm.TableTensor:
        return sdm.TableTensor(
            columns={"categorical": ["B"]},
            categorical=sdm.CategoricalTensor(
                code=torch.tensor([[0], [1]]),
                categories=(torch.tensor(categories),),
            ),
        )

    x, background = table([0, 1]), table([1, 0])
    model = sdm.models.TabICLv2(pretrained=False)
    model.fit(x, x["B"])

    with pytest.raises(ValueError, match="share their categories"):
        ShapleyExplainer(space="raw")(
            model,
            x,
            output="0",
            background=background,
            budget=2,
        )


@withCUDA
@pytest.mark.parametrize("dtype", [torch.int64, torch.float32])
def test_recontextualized_shapley_explainer(
    dtype: torch.dtype,
    device: torch.device,
) -> None:
    pytest.importorskip("shapiq")

    x = sdm.TableTensor(
        columns={"numerical": ["A"], "categorical": ["B"]},
        numerical=torch.randn(32, 1, device=device),
        categorical=sdm.CategoricalTensor(
            code=torch.randint(0, 2, (32, 1), device=device),
            categories=(torch.arange(2, device=device),),
        ),
    )

    model = sdm.models.TabICLv2(pretrained=False, device=device)

    explainer = RecontextualizedShapleyExplainer()
    assert repr(explainer) == "RecontextualizedShapleyExplainer()"

    out = explainer(
        model,
        x_context=x,
        y_context=x["A"] if dtype.is_floating_point else x["B"],
        x_query=x[:2],
        output="q500" if dtype.is_floating_point else "0",
        budget=4,
    )
    assert len(out) == 2
    for value in out:
        assert value.n_players == x.size(-1)
        attributions = value.get_n_order_values(1)
        assert attributions.shape == (2,)
        assert np.isfinite(attributions).all()
        assert np.isfinite(value.baseline_value)
