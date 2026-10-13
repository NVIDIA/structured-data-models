# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import torch
import torch.nn.functional as F
from torch import Tensor

from train.engine import train_step


def test_updates_an_ordinary_model_and_clears_gradients() -> None:
    model = torch.nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        model.weight.fill_(1.0)
    x = torch.tensor([[1.0], [2.0]])
    y = torch.zeros_like(x)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

    def loss(model: torch.nn.Linear, batch: tuple[Tensor, Tensor]) -> Tensor:
        features, targets = batch
        return F.mse_loss(model(features), targets)

    first = train_step(model, (x, y), loss, optimizer)
    assert not first.requires_grad
    torch.testing.assert_close(first, torch.tensor(2.5))
    torch.testing.assert_close(model(x), torch.tensor([[0.5], [1.0]]))

    second = train_step(model, (x, y), loss, optimizer)
    torch.testing.assert_close(second, torch.tensor(0.625))
    torch.testing.assert_close(model(x), torch.tensor([[0.25], [0.5]]))
