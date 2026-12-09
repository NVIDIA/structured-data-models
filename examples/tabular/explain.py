# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare feature importances of TabICLv2 across explanation methods.

Requires ``pip install shapiq captum matplotlib scikit-learn``.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from captum.attr import FeatureAblation, GradientShap, IntegratedGradients
from sklearn.datasets import fetch_california_housing

import sdm

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
df = fetch_california_housing(as_frame=True).frame.sample(550, random_state=0)
table = sdm.TableTensor.from_pandas(
    df=df,
    stypes=sdm.infer_stypes(df),
    device=device,
)
x_context = table[:500].drop_columns("MedHouseVal")
y_context = table[:500, "MedHouseVal"]
x_query = table[500:].drop_columns("MedHouseVal")
output = "q500"  # Explain the predicted median.

model = sdm.models.TabICLv2(task="regression", device=device)
generator = torch.Generator(device).manual_seed(0)
importance: dict[str, pd.Series] = {}

# 1. Explain the fixed fitted model (how much it relies on each column):
model.fit(x_context, y_context, generator=generator)
y_pred = model.predict(x_query)[output]

# Captum explains the model output w.r.t. preprocessed features, whose
# columns are shuffled by the recipe:
x_pre = model.recipe.features.transform(x_query)
background = model.recipe.features.transform(x_context).numerical
baseline = background.mean(dim=0, keepdim=True)


def forward(values: torch.Tensor) -> torch.Tensor:  # [R, D] -> [R]
    table = sdm.TableTensor.from_tensor(
        tensor=values,
        columns=x_pre.numerical_columns,
    )
    return model.predict(table)[output].numerical[0].squeeze(-1)


# Disable the recipe stages while attributing the model output:
recipe = model.recipe
stages = recipe.features, recipe.target, recipe.output
recipe.features = recipe.target = recipe.output = None
try:
    captum = {
        "Integrated Gradients": IntegratedGradients(forward).attribute(
            inputs=x_pre.numerical,
            baselines=baseline,
            n_steps=64,
        ),
        "GradientSHAP": GradientShap(forward).attribute(
            inputs=x_pre.numerical,
            baselines=background,
            n_samples=32,
        ),
        "Feature Ablation": FeatureAblation(forward).attribute(
            inputs=x_pre.numerical,
            baselines=baseline,
        ),
    }
finally:
    recipe.features, recipe.target, recipe.output = stages

for name, attributions in captum.items():
    importance[name] = pd.Series(
        data=attributions.abs().mean(dim=0).cpu().numpy(),
        index=x_pre.numerical_columns,
    )

# Saliency:
saliency = sdm.explain.SaliencyExplainer()(model, x_query, output=output)
importance["Saliency"] = saliency.to_pandas().mean(axis=0)

# Shapley:
budget = 2 ** x_query.size(-1)
shapley = sdm.explain.ShapleyExplainer(imputer="baseline")(
    model=model,
    x=x_query,
    output=output,
    background=x_context,
    budget=budget,
    generator=generator,
)
importance["Shapley"] = pd.Series(
    data=np.abs([v.get_n_order_values(1) for v in shapley]).mean(axis=0),
    index=shapley[0].feature_names,
)

# Permutation:
permutation = sdm.explain.PermutationExplainer(num_repeats=5)(
    model=model,
    x=x_query,
    y=y_pred,
    generator=generator,
)
importance["Permutation"] = permutation.to_pandas().mean(axis=0)

# Partial Dependence:
partial_dependence = sdm.explain.PartialDependenceExplainer()(
    model=model,
    x=x_query,
    output=output,
)
importance["Partial Dependence"] = pd.Series(
    {
        name: curve.std().item()
        for name, (_, curve) in partial_dependence.items()
    }
)

# 2. Drop columns from both context and query (what each column adds when the
# model refits its context and can fall back on the remaining columns):

# Recontextualized Shapley:
recontextualized = sdm.explain.RecontextualizedShapleyExplainer()(
    model=model,
    x_context=x_context,
    y_context=y_context,
    x_query=x_query,
    output=output,
    budget=budget,
    generator=generator,
)
importance["Recontextualized Shapley"] = pd.Series(
    data=np.abs([v.get_n_order_values(1) for v in recontextualized]).mean(
        axis=0
    ),
    index=recontextualized[0].feature_names,
)

# Leave-One-Covariate-Out (LOCO):
loco = sdm.explain.LOCOExplainer()(
    model=model,
    x_context=x_context,
    y_context=y_context,
    x_query=x_query,
    y_query=y_pred,
    generator=generator,
)
importance["LOCO"] = loco.to_pandas().iloc[0]

# Share of the total importance per method:
share = pd.DataFrame(importance).clip(lower=0.0)
share = share / share.sum(axis=0)

ax = share.plot(
    kind="barh",
    figsize=(10, 7),
    width=0.8,
    xlabel="Share of feature importance",
)
ax.invert_yaxis()

path = "feature_importance.png"
plt.tight_layout()
plt.savefig(path, dpi=150)
plt.close()
print(f"Feature importance plot has been saved to '{path}'")
