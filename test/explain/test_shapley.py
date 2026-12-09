# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest
import torch

import sdm
from sdm.explain import RecontextualizedShapleyExplainer, ShapleyExplainer
from sdm.testing import withCUDA


@withCUDA
@pytest.mark.parametrize("dtype", [torch.int64, torch.float32])
@pytest.mark.parametrize("imputer", ["marginal", "baseline"])
def test_shapley_explainer(
    imputer: str,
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
    y = x["A"] if dtype.is_floating_point else x["B"]

    model = sdm.models.TabICLv2(pretrained=False, device=device)
    model.fit(x, y)

    output = "q500" if dtype.is_floating_point else "0"
    # Shapley values explain predictions before the inverse target transform:
    recipe = model.recipe
    x_preprocessed = recipe.features.transform(x[:2])
    stages = recipe.features, recipe.target
    recipe.features = recipe.target = None
    prediction = model.predict(x_preprocessed)[output]
    recipe.features, recipe.target = stages
    prediction = prediction.numerical.squeeze(-1).cpu()

    explainer = ShapleyExplainer(imputer=imputer)
    assert repr(explainer) == f"ShapleyExplainer(imputer={imputer!r})"

    out = explainer(
        model,
        x[:2],
        output=output,
        background=x[:4],
        budget=4,
    )
    assert len(out) == 2
    for value, expected in zip(out, prediction):
        attributions = value.get_n_order_values(1)
        assert attributions.shape == (2,)
        assert np.isfinite(attributions).all()
        np.testing.assert_allclose(
            attributions.sum() + value.baseline_value,
            expected.numpy(),
            atol=1e-5,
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
