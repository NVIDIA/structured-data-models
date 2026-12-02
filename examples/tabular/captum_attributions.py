# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Explain TabICLv2 predictions with Captum."""

import torch
from captum.attr import GradientShap, IntegratedGradients
from sklearn.datasets import load_breast_cancer

import sdm

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
df = load_breast_cancer(as_frame=True).frame
table = sdm.TableTensor.from_pandas(
    df=df,
    stypes=sdm.infer_stypes(df, overrides={"target": "categorical"}),
    device=device,
)
x, y = table.drop_columns("target"), table[:, "target"]
model = sdm.models.TabICLv2(device=device)
model.fit(x[:300], y[:300], num_estimators=1)

# Captum attributes model inputs, i.e., the preprocessed query features:
x_query = model.preprocess(x[300:304])[0]
background = model.preprocess(x[:100])[0].numerical
columns = x_query.numerical_columns


def forward(values: torch.Tensor) -> torch.Tensor:  # [R, D] -> [R]
    table = sdm.TableTensor.from_tensor(values, columns=columns)
    out = model.predict_preprocessed(table)
    # Raw class "1" logit. Use `model.postprocess(out)` for probabilities:
    return out[0]["1"].numerical.squeeze(-1)


ig = IntegratedGradients(forward)
attributions, delta = ig.attribute(
    x_query.numerical,
    baselines=background.mean(dim=0, keepdim=True),
    n_steps=32,
    return_convergence_delta=True,
)
print("Integrated Gradients:")
print(sdm.TableTensor.from_tensor(attributions, columns=columns).to_pandas())
print("Convergence delta:", delta)

gs = GradientShap(forward)
attributions = gs.attribute(
    x_query.numerical,
    baselines=background,
    n_samples=32,
    stdevs=0.1,
)
print("GradientSHAP:")
print(sdm.TableTensor.from_tensor(attributions, columns=columns).to_pandas())
