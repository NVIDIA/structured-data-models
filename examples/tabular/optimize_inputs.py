# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Find inputs that minimize a target via gradients through KumoTabular.

Noisy measurements of an unknown response curve serve as the context. Starting
from a few candidate settings, gradient descent on the predicted response moves
each candidate into a nearby minimum of the curve, which the true response
confirms.
"""

import torch
from torch import Tensor

import sdm


def response(x: Tensor) -> Tensor:
    return (3 * x).sin() + 0.3 * x.square()


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
x = torch.empty(256, 1, device=device).uniform_(-3, 3)
y = response(x) + 0.05 * torch.randn_like(x)

# `predict` differentiates only with respect to the query, so freeze the model:
model = sdm.models.KumoTabular(
    task="regression",
    size="small",
    device=device,
).requires_grad_(False)
model.fit(x=x, y=y)

candidates = torch.tensor([[-2.0], [0.3], [0.8]], device=device)
query = candidates.clone().requires_grad_()
optimizer = torch.optim.Adam([query], lr=0.05)
for _ in range(100):
    optimizer.zero_grad()
    # Predictions are quantiles, whose mean is the expected response:
    model.predict(query).numerical.mean(dim=-1).sum().backward()
    optimizer.step()

optimum = query.detach()
predicted = model.predict(optimum).numerical.mean(dim=-1)
for start, end, y_predicted, y_true in zip(
    candidates.squeeze(-1).tolist(),
    optimum.squeeze(-1).tolist(),
    predicted.tolist(),
    response(optimum).squeeze(-1).tolist(),
    strict=True,
):
    print(
        f"x: {start:+.2f} -> {end:+.2f}, "
        f"predicted y: {y_predicted:+.2f}, true y: {y_true:+.2f}"
    )
