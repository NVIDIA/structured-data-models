# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import torch

import sdm

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
x = torch.empty(256, 1, device=device).uniform_(-3, 3)
y = (3 * x).sin() + 0.3 * x.square() + 0.05 * torch.randn_like(x)

# Freeze the model, whose parameters `predict` cannot fully differentiate, so
# gradients reach the query only:
model = sdm.models.KumoTabular(
    task="regression",
    size="small",
    device=device,
).requires_grad_(False)
model.fit(x, y)

# Minimize the predicted mean of y. Query rows are predicted independently,
# so all start points move at once:
start = torch.tensor([[-2.0], [0.3], [0.8]], device=device)
query = start.clone().requires_grad_()
optimizer = torch.optim.Adam([query], lr=0.05)
for _ in range(100):
    optimizer.zero_grad()
    model.predict(query).numerical.mean(dim=-1).sum().backward()
    optimizer.step()

predicted = model.predict(query.detach()).numerical.mean(dim=-1)
for x0, x1, y1 in zip(
    start.squeeze(-1).tolist(),
    query.squeeze(-1).tolist(),
    predicted.tolist(),
    strict=True,
):
    print(f"x: {x0:+.2f} -> {x1:+.2f}, predicted mean of y: {y1:+.2f}")
