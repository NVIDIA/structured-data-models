# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Benchmark-only eager execution variants; no changes to model parameters."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
from torch import Tensor

from sdm.models.tabiclv2.row_embedding import RowEmbedding


def reuse_self_attention(module: torch.nn.Module) -> None:
    original = module.forward

    def forward(*args: Any, **kwargs: Any) -> Any:
        if kwargs.get("key_value") is kwargs.get("query"):
            kwargs["key_value"] = None
        return original(*args, **kwargs)

    module.forward = forward


def stack_embedding(
    self: RowEmbedding,
    x: Tensor,
    y: Tensor,
    *,
    num_classes: int | None = None,
    cache: Any = None,
    column_chunk: int,
    row_chunk: int,
) -> Tensor:
    assert not torch.is_grad_enabled()
    assert cache is None
    *batch, rows, columns = x.shape
    train = y.size(-1)
    group, channels = self.lin.in_features, self.lin.out_features
    readouts = self.readout_token.size(0)
    shifts = 2 ** torch.arange(group, device=x.device)
    index = (
        torch.arange(columns, device=x.device)[:, None] + shifts
    ) % columns
    grouped = x[..., index].transpose(-2, -3)  # [..., C, R, G]
    if self.y_emb is not None:
        assert num_classes is not None
        assert num_classes <= self.num_classes
        labels = self.y_emb(y).unsqueeze(-3)
    else:
        assert self.y_lin is not None
        labels = self.y_lin(y.unsqueeze(-1)).unsqueeze(-3)
    dtype = (
        torch.get_autocast_dtype(x.device.type)
        if torch.is_autocast_enabled(x.device.type)
        else x.dtype
    )
    cells = torch.empty(
        (*batch, rows, readouts + columns, channels),
        device=x.device,
        dtype=dtype,
    )
    for start in range(0, columns, column_chunk):
        end = min(start + column_chunk, columns)
        state = self.lin(grouped[..., start:end, :, :].contiguous())
        state[..., :train, :] += labels.to(state.dtype)
        for layer in self.col_layers:
            state = layer(
                query=state, key_value=state[..., :train, :], out=state
            )
        cells[..., readouts + start : readouts + end, :] = state.transpose(
            -2, -3
        )
    del state, labels, grouped
    result = torch.empty(
        (*batch, rows, readouts * channels),
        device=x.device,
        dtype=torch.float32
        if torch.is_autocast_enabled(x.device.type)
        else cells.dtype,
    )
    for start in range(0, rows, row_chunk):
        end = min(start + row_chunk, rows)
        state = cells[..., start:end, :, :]
        state[..., :readouts, :] = self.readout_token
        for i, layer in enumerate(self.row_layers):
            last = i == len(self.row_layers) - 1
            query = state[..., :readouts, :] if last else state
            state = layer(
                query=query, key_value=state if last else None, out=query
            )
        result[..., start:end, :] = self.norm(state).flatten(-2)
    return result


def adaptive_embedding(
    self: RowEmbedding,
    x: Tensor,
    y: Tensor,
    *,
    original: Callable[..., Tensor],
    num_classes: int | None = None,
    cache: Any = None,
) -> Tensor:
    # GB10 tuning results: avoid extra launches for small tables, and keep
    # the row working set smaller as tables get wider.
    if (
        x.numel() < 65_536
        or cache is not None
        or (num_classes is not None and num_classes > self.num_classes)
    ):
        return original(x, y, num_classes=num_classes, cache=cache)
    rows, columns = x.shape[-2:]
    return stack_embedding(
        self,
        x,
        y,
        num_classes=num_classes,
        column_chunk=max(8, min(columns, 32_768 // rows)),
        row_chunk=min(512, max(128, 16_384 // columns)),
    )
