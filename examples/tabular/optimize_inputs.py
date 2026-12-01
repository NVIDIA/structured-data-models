# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import torch
from sklearn.datasets import fetch_openml

import sdm

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
df = fetch_openml(data_id=44959, as_frame=True).frame  # UCI concrete
data = torch.tensor(df.to_numpy(), dtype=torch.float32, device=device)
# Ingredients in kg/m³, age in days, and compressive strength in MPa:
x, y = data[:, :-1], data[:, -1:]

# `predict` differentiates only with respect to the query, so freeze the model:
model = sdm.models.KumoTabular(task="regression", device=device)
model.requires_grad_(False).fit(x=x, y=y)

# Strengthen 28-day mixes by adjusting their ingredients within measured
# ranges, where data supports the model:
start = x[x[:, -1] == 28][:5]
mix = start[:, :-1].clone().requires_grad_()
lower, upper = x[:, :-1].aminmax(dim=0)
optimizer = torch.optim.Adam([mix], lr=1.0)
for _ in range(200):
    optimizer.zero_grad()
    query = torch.cat([mix, start[:, -1:]], dim=-1)
    # Predictions are quantiles, whose mean is the expected strength:
    strength = model.predict(query).numerical.mean(dim=-1)
    strength.sum().neg().backward()
    optimizer.step()
    with torch.no_grad():
        mix.clamp_(lower, upper)

print(f"Optimized strength (MPa): {[round(s, 1) for s in strength.tolist()]}")
