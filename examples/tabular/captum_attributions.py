# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Explain TabICLv2 predictions with Captum."""

import torch
from captum.attr import FeatureAblation, IntegratedGradients
from sklearn.datasets import load_breast_cancer

import sdm

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
df = load_breast_cancer(as_frame=True).frame
table = sdm.TableTensor.from_pandas(
    df=df,
    stypes=sdm.infer_stypes(df, overrides={"target": "categorical"}),
    device=device,
)
x = table.drop_columns("target")
model = sdm.models.TabICLv2(device=device)
model.fit(x[:300], table[:300, "target"], num_estimators=1)

# Limit the example to two held-out rows to keep attribution runtime small.
x_query = x[300:302]
baseline = x[:1]

# Explain the raw class 1 logit with respect to preprocessed feature cells.
explainer = sdm.explain.CaptumExplainer(IntegratedGradients)
attributions, delta = explainer(
    model,
    x_query,
    output="1",
    baselines=baseline,
    n_steps=32,
    internal_batch_size=2,
    return_convergence_delta=True,
)
print("Integrated Gradients:", attributions)
print("Convergence delta:", delta)

# Select the processed class 1 probability instead of the default raw logit.
explainer = sdm.explain.CaptumExplainer(
    FeatureAblation, output_mode="prediction"
)
attributions = explainer(model, x_query, output="1", baselines=baseline)
print("Feature ablation:", attributions)
