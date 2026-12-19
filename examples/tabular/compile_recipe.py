# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run with --trace to see graph capture and reuse without Inductor startup."""

import sys
from collections.abc import Callable
from typing import Any

import torch

import sdm


def trace(graph: torch.fx.GraphModule, inputs: list[Any]) -> Callable:
    """Print once on capture and again whenever the graph actually runs."""
    # Only the four-option numerical recipe uses rank interpolation.
    region = "features" if "searchsorted" in graph.code else "network"
    print(f"  capture {region}")

    def run(*args: Any) -> Any:
        print(f"  execute {region}")
        return graph(*args)

    return run


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = sdm.models.KumoTabular(
    task="regression", size="small", pretrained=False, device=device
)
# Make predictions sensitive to inputs without downloading a checkpoint.
for parameter in model.parameters():
    if not parameter.any():
        torch.nn.init.normal_(parameter, std=0.02)

if "--trace" in sys.argv:
    model.compile(backend=trace)
else:
    model.compile()

for name, rows in [("first", 32), ("refit", 48)]:
    columns = tuple(f"{name}_{i}" for i in range(6))
    x = sdm.TableTensor.from_tensor(
        torch.randn(rows, 6, device=device), columns=columns
    )
    y = torch.randn(rows, 1, device=device)
    q = sdm.TableTensor.from_tensor(
        torch.randn(9, 6, device=device), columns=columns
    )
    print(f"{name}: fit {rows} rows")
    model.fit(x, y, num_estimators=4, estimator_batch_size=None)
    print("predict")
    prediction = model.predict(q)
    print("predict again")
    torch.testing.assert_close(
        model.predict(q).numerical, prediction.numerical
    )
