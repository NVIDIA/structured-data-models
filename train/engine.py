# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Callable
from typing import TypeVar

from torch import Tensor
from torch.nn import Module
from torch.optim import Optimizer

Model = TypeVar("Model", bound=Module)
Batch = TypeVar("Batch")


def train_step(
    model: Model,
    batch: Batch,
    loss_fn: Callable[[Model, Batch], Tensor],
    optimizer: Optimizer,
) -> Tensor:
    """Update a model from one batch and return its detached scalar loss.

    Args:
        model: Model whose parameters are being trained.
        batch: Batch accepted by the loss callable.
        loss_fn: Callable computing a scalar loss from the model and batch.
        optimizer: Optimizer over the model's trainable parameters.
    """
    optimizer.zero_grad(set_to_none=True)
    loss = loss_fn(model, batch)
    loss.backward()
    optimizer.step()
    return loss.detach()
