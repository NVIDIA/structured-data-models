# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare feature importances of TabICLv2 across explanation methods.

Requires ``pip install "structured-data-models[explain]" captum scikit-learn``.
"""

import numpy as np
import pandas as pd
import torch
from captum.attr import FeatureAblation, GradientShap, IntegratedGradients
from sklearn.datasets import fetch_california_housing

import sdm

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
df = fetch_california_housing(as_frame=True).frame.sample(3000, random_state=0)
table = sdm.TableTensor.from_pandas(
    df, stypes=sdm.infer_stypes(df), device=device
)
x, y = table.drop_columns("MedHouseVal"), table["MedHouseVal"]
x_context, y_context = x[:2000], y[:2000]
x_query, y_query = x[2000:], y[2000:]
x_explain = x_query[:50]  # Rows to attribute predictions of.
output = "q500"  # Explain the predicted median.

model = sdm.models.TabICLv2(task="regression", device=device)
generator = torch.Generator(device).manual_seed(0)
model.fit(x_context, y_context, num_estimators=1, generator=generator)

# Captum explains the model output w.r.t. preprocessed features, whose
# columns are shuffled by the recipe:
x_pre = model.preprocess(x_explain)[0]
background = model.preprocess(x_context)[0].numerical
columns = x_pre.numerical_columns


def forward(values: torch.Tensor) -> torch.Tensor:  # [R, D] -> [R]
    table = sdm.TableTensor.from_tensor(values, columns=columns)
    out = model.predict_preprocessed(table)
    return out[0][output].numerical.squeeze(-1)


baseline = background.mean(dim=0, keepdim=True)
attributions = {
    "Integrated Gradients": IntegratedGradients(forward).attribute(
        x_pre.numerical, baselines=baseline, n_steps=64
    ),
    "GradientSHAP": GradientShap(forward).attribute(
        x_pre.numerical, baselines=background, n_samples=32
    ),
    "Feature Ablation": FeatureAblation(forward).attribute(
        x_pre.numerical, baselines=baseline
    ),
}
attributions["Saliency"] = sdm.explain.SaliencyExplainer()(
    model, x_explain, output=output
).numerical

# Shapley values are exact with a budget of all 2^D column subsets:
budget = 2 ** x.size(-1)
shapley = sdm.explain.ShapleyExplainer(imputer="baseline")(
    model,
    x_explain,
    output=output,
    background=x_context,
    budget=budget,
    generator=generator,
)
attributions["Shapley"] = np.stack([v.get_n_order_values(1) for v in shapley])
recontextualized = sdm.explain.RecontextualizedShapleyExplainer()(
    model,
    x_context=x_context[:500],  # Each subset refits the context.
    y_context=y_context[:500],
    x_query=x_explain,
    output=output,
    budget=budget,
    num_estimators=1,
    generator=generator,
)

# Reduce every method to one importance per column:
importance = {
    name: pd.Series(
        np.abs(np.asarray(torch.as_tensor(attr).cpu())).mean(axis=0),
        index=columns,
    )
    for name, attr in attributions.items()
}
recontextualized = np.stack(
    [v.get_n_order_values(1) for v in recontextualized]
)
importance["Recontextualized Shapley"] = pd.Series(  # Raw column order.
    np.abs(recontextualized).mean(axis=0), index=x.numerical_columns
)
permutation = sdm.explain.PermutationExplainer(num_repeats=5)(
    model, x_query, y_query, generator=generator
)
importance["Permutation"] = permutation.to_pandas().mean(axis=0)
loco = sdm.explain.LOCOExplainer()(
    model,
    x_context,
    y_context,
    x_query,
    y_query,
    num_estimators=1,
    generator=generator,
)
importance["LOCO"] = loco.to_pandas().iloc[0]
partial_dependence = sdm.explain.PartialDependenceExplainer()(
    model, x_query, output=output
)
importance["Partial Dependence"] = pd.Series(
    {
        name: curve.std().item()
        for name, (_, curve) in partial_dependence.items()
    }
)

# Share of the total importance per method, most important columns first:
share = pd.DataFrame(importance).clip(lower=0.0)
share = share / share.sum(axis=0)
share = share.loc[share.mean(axis=1).sort_values(ascending=False).index]
print(share.round(2).to_string())
