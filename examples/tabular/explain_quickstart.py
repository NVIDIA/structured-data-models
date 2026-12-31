# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Explain a KumoTabular classifier on the breast cancer dataset."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shapiq
import torch
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import roc_auc_score

import sdm

SEED = 42


def save(path: str) -> None:
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved '{path}'")


# Fit the model ###############################################################
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
data = load_breast_cancer(as_frame=True)
df = data.data.copy()
df["diagnosis"] = data.target_names[data.target]

table = sdm.TableTensor.from_pandas(
    df=df,
    stypes=sdm.infer_stypes(df),
    device=device,
)
table = table[
    torch.randperm(
        len(table),
        generator=torch.Generator(device).manual_seed(SEED),
        device=device,
    )
]
train, test = table[:400], table[400:]
x_train, y_train = train.drop_columns("diagnosis"), train["diagnosis"]
x_test, y_test = test.drop_columns("diagnosis"), test["diagnosis"]

model = sdm.models.KumoTabular(
    task="classification",
    size="small",
    device=device,
)
# Shapley explainers require a single estimator, which also keeps them fast:
model.fit(
    x=x_train,
    y=y_train,
    num_estimators=1,
    generator=torch.Generator(device).manual_seed(SEED),
)

output = "malignant"  # The predicted column that the explanations explain.
y_pred = model.predict(x_test).to_pandas()[output]
y_true = y_test.to_pandas()["diagnosis"]
print(f"Test ROC AUC: {roc_auc_score(y_true == output, y_pred):.3f}")

# Shapley values ##############################################################
# The budget is the number of sampled feature subsets per row: 2**11 of the
# 2**30 possible subsets give rough but useful values here.
rows = x_test[:64]
values = sdm.explain.ShapleyExplainer(imputer="baseline")(
    model,
    rows,
    output=output,
    background=x_train,
    budget=2**11,
    generator=torch.Generator(device).manual_seed(SEED),
)
names = values[0].feature_names

# The SHAP values of one row lead from the base value to its prediction:
shapiq.plot.waterfall_plot(
    values[0],
    feature_names=names,
    abbreviate=False,
)
save("shapley_waterfall.png")

# The SHAP values of all rows, colored by the (preprocessed) feature value:
shapiq.plot.beeswarm_plot(
    values,
    model.recipe.features.transform(rows).numerical.cpu().numpy(),
    feature_names=names,
    abbreviate=False,
    show=False,
)
save("shapley_beeswarm.png")

# Pairwise interactions #######################################################
# With `max_order=2`, the prediction splits into main effects and pairwise
# interactions (k-SII). Pairs need more subsets than single features.
interactions = sdm.explain.ShapleyExplainer(imputer="baseline", max_order=2)(
    model,
    rows[:1],
    output=output,
    background=x_train,
    budget=2**13,
    generator=torch.Generator(device).manual_seed(SEED),
)[0]
pairs = pd.Series(
    {
        (names[key[0]], names[key[1]]): value  # Keys are feature positions.
        for key, value in interactions.dict_values.items()
        if len(key) == 2
    },
    name="Pairwise k-SII",
)
print(pairs.sort_values(key=abs, ascending=False).head(5))

# Recontextualized Shapley values #############################################
# Instead of imputing a removed feature, drop it from the in-context and the
# query rows, so that the model predicts as if it had never seen it. This takes
# one model call per feature subset.
recontextualized = sdm.explain.RecontextualizedShapleyExplainer()(
    model,
    x_train,
    y_train,
    rows,
    output=output,
    budget=2**11,
    num_estimators=1,  # Repeat the arguments of the fit.
    generator=torch.Generator(device).manual_seed(SEED),
)


def mean_abs(values: list[shapiq.InteractionValues]) -> np.ndarray:
    return np.abs([value.get_n_order_values(1) for value in values]).mean(0)


ax = (
    pd.DataFrame(
        {
            "Imputed": mean_abs(values),
            "Recontextualized": mean_abs(recontextualized),
        },
        index=names,
    )
    .sort_values("Imputed", ascending=False)
    .head(10)
    .plot.barh(figsize=(8, 4))
)
ax.invert_yaxis()
ax.set_xlabel("Mean absolute SHAP value")
save("shapley_recontextualized.png")

# ICE and partial dependence ##################################################
# ICE sets a feature to each value of a grid and predicts every row again.
# Partial dependence averages these curves over the rows.
inputs = ["worst area", "mean radius", "mean compactness"]
ice = sdm.explain.ICEExplainer()(model, rows, output=output, inputs=inputs)
dependence = sdm.explain.PartialDependenceExplainer()(
    model,
    rows,
    output=output,
    inputs=inputs,
)
_, axes = plt.subplots(ncols=3, figsize=(12, 3.5), sharey=True)
for name, ax in zip(inputs, axes):
    grid, curves = ice[name]  # [G], [R, G]
    _, average = dependence[name]  # [G]
    ax.plot(
        grid.cpu(), curves.t().cpu(), color="0.5", linewidth=0.5, alpha=0.5
    )
    ax.plot(grid.cpu(), average.cpu(), linewidth=2.5)
    ax.set_xlabel(name)
axes[0].set_ylabel("Predicted probability of malignancy")
save("ice_partial_dependence.png")

# Feature importance ##########################################################
# Permutation shuffles a feature across the test rows. LOCO leaves it out of
# the in-context and the test rows, so that the model can fall back on others.
permutation = sdm.explain.PermutationExplainer(num_repeats=10)(
    model,
    x_test,
    y_test,
    generator=torch.Generator(device).manual_seed(SEED),
)
loco = sdm.explain.LOCOExplainer()(
    model,
    x_train,
    y_train,
    x_test,
    y_test,
    num_estimators=1,  # Repeat the arguments of the fit.
    generator=torch.Generator(device).manual_seed(SEED),
)
importance = pd.DataFrame(
    {
        "Permutation": permutation.to_pandas().mean(),
        "LOCO": loco.to_pandas().iloc[0],
    }
).sort_values("Permutation", ascending=False)
ax = importance.head(10).plot.barh(figsize=(8, 4))
ax.invert_yaxis()
ax.set_xlabel("Increase in log loss")
save("feature_importance.png")
