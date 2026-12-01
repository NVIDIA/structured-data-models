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

# Strengthen all measured 28-day mixes by adjusting their ingredients. Age is
# when strength is measured, not a mix property, so it stays fixed:
start = x[x[:, -1] == 28]
lower, upper = x[:, :-1].aminmax(dim=0)
# Optimize ingredients as fractions of their measured ranges, which keeps them
# where data supports the model and makes steps comparable across ingredients:
fraction = ((start[:, :-1] - lower) / (upper - lower)).requires_grad_()
optimizer = torch.optim.Adam([fraction], lr=0.02)
for _ in range(200):
    optimizer.zero_grad()
    mix = lower + fraction * (upper - lower)
    query = torch.cat([mix, start[:, -1:]], dim=-1)
    # Predictions are quantiles, whose mean is the expected strength:
    strength = model.predict(query).numerical.mean(dim=-1)
    strength.sum().neg().backward()
    optimizer.step()
    with torch.no_grad():
        fraction.clamp_(0, 1)

best = strength.argmax()
print(f"Strongest predicted mix: {strength[best]:.1f} MPa")
for name, amount in zip(df.columns[:-2], mix[best].tolist(), strict=True):
    print(f"  {name}: {amount:.1f} kg/m³")
