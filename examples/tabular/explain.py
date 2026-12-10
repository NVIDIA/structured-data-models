# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Evaluate feature importances of TabICLv2 across explanation methods."""

import captum
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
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
model.fit(x_context, y_context)
y_pred = model.predict(x_query)[output]

importance: dict[str, pd.Series] = {}
# Captum ######################################################################
processor = model.recipe.features
x = processor.transform(x_query)
background = processor.transform(x_context).numerical
baseline = background.mean(dim=0, keepdim=True)


def forward(values: torch.Tensor) -> torch.Tensor:  # [R, D] -> [R]
    table = sdm.TableTensor.from_tensor(values, columns=x.numerical_columns)
    return model.predict(table)[output].numerical.squeeze(-1)


# Disable the recipe stages while attributing the model output:
model.recipe.features = None
attributions = {
    "Integrated Gradients": captum.attr.IntegratedGradients(forward).attribute(
        inputs=x.numerical,
        baselines=baseline,
        n_steps=64,
    ),
    "Gradient SHAP": captum.attr.GradientShap(forward).attribute(
        inputs=x.numerical,
        baselines=background,
        n_samples=32,
    ),
    "Feature Ablation": captum.attr.FeatureAblation(forward).attribute(
        inputs=x.numerical,
        baselines=baseline,
    ),
}
model.recipe.features = processor
for name, attribution in attributions.items():
    importance[name] = pd.Series(
        data=attribution.abs().mean(dim=0).cpu().numpy(),
        index=x.numerical_columns,
    )

# Saliency ####################################################################
saliency = sdm.explain.SaliencyExplainer()(model, x_query, output=output)
importance["Saliency"] = saliency.to_pandas().mean(axis=0)

# Shapley #####################################################################
shapley = sdm.explain.ShapleyExplainer(imputer="baseline")(
    model=model,
    x=x_query,
    output=output,
    background=x_context,
    budget=2 ** x_query.size(-1),
)
importance["Shapley"] = pd.Series(
    data=np.abs([v.get_n_order_values(1) for v in shapley]).mean(axis=0),
    index=shapley[0].feature_names,
)

# Permutation #################################################################
permutation = sdm.explain.PermutationExplainer()(model, x_query, y_pred)
importance["Permutation"] = permutation.to_pandas().mean(axis=0)

# Partial Dependence ##########################################################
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

# Recontextualized Shapley ####################################################
recontextualized = sdm.explain.RecontextualizedShapleyExplainer()(
    model=model,
    x_context=x_context,
    y_context=y_context,
    x_query=x_query,
    output=output,
    budget=2 ** x_query.size(-1),
)
importance["Recontextualized Shapley"] = pd.Series(
    data=np.abs([v.get_n_order_values(1) for v in recontextualized]).mean(
        axis=0
    ),
    index=recontextualized[0].feature_names,
)

# Leave-One-Covariate-Out (LOCO) ##############################################
loco = sdm.explain.LOCOExplainer()(
    model=model,
    x_context=x_context,
    y_context=y_context,
    x_query=x_query,
    y_query=y_pred,
)
importance["LOCO"] = loco.to_pandas().iloc[0]

# Generate Feature Importance Plot ############################################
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
