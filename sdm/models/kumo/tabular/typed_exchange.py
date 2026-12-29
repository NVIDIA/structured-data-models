# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Typed per-estimator feature exchange without host materialization."""

from __future__ import annotations

from math import prod
from typing import TYPE_CHECKING

import torch
from torch import Tensor

if TYPE_CHECKING:
    from sdm.models.kumo.tabular.prepared import PreparedInputs


def exchange_member(
    prepared: PreparedInputs,
    table: Tensor,
    local_names: tuple[str, ...],
    owner_names: tuple[tuple[str, ...], ...],
    selected: tuple[str, ...],
    row_bounds: list[tuple[int, int]],
) -> tuple[Tensor, Tensor]:
    """Redistribute one estimator's owned features and context means."""
    control = prepared.control
    assert control is not None
    control.check()
    rank, world = prepared.partition.rank, prepared.partition.world_size
    state = {}

    def allocate() -> None:
        if (
            tuple(local_names) != tuple(owner_names[rank])
            or table.dtype != torch.float32
        ):
            raise ValueError(
                "Fitted owner schema or preprocessing dtype changed"
            )
        if len(owner_names) != world or table.shape[-1] != len(local_names):
            raise ValueError("Invalid owner count or local feature width")
        flat_names = [name for names in owner_names for name in names]
        if len(flat_names) != len(set(flat_names)):
            raise ValueError("Duplicate feature ownership")
        batch = table.shape[:-2]
        rows = table.shape[-2]
        if len(row_bounds) != world or any(
            not 0 <= left <= right <= rows for left, right in row_bounds
        ):
            raise ValueError("Invalid row partition")
        # All destinations use the same fitted column order. Map each
        # selected column to its owner once, then vary only the row slice.
        owners = {
            name: (source, index)
            for source, names in enumerate(owner_names)
            for index, name in enumerate(names)
        }
        if any(name not in owners for name in selected):
            raise ValueError("Destination features not covered exactly once")
        positions: list[list[int]] = [[] for _ in owner_names]
        local_columns = []
        for position, name in enumerate(selected):
            source, index = owners[name]
            positions[source].append(position)
            if source == rank:
                local_columns.append(index)
        # Preserve the original sequence of sign/cast/nanmean operations, now
        # on the processing device. CUDA rounding parity is a validation gate.
        mean = table.nanmean(dim=-2, keepdim=True)
        mean = mean.masked_fill(mean.isnan(), 0)
        sends, chunks = [], []
        indices = torch.tensor(
            local_columns, dtype=torch.int64, device=table.device
        )
        means = mean.index_select(-1, indices)
        for left, right in row_bounds:
            values = table[..., left:right, :].index_select(-1, indices)
            chunk = torch.cat((values.reshape(-1), means.reshape(-1)))
            chunks.append(chunk)
            sends.append(chunk.numel())
        send = torch.cat(chunks).to(control.device)
        left, right = row_bounds[rank]
        local_rows = right - left
        receives = [
            prod(batch) * (local_rows + 1) * len(owner) for owner in positions
        ]
        state.update(
            send=send,
            receive=torch.empty(
                sum(receives), dtype=torch.float32, device=control.device
            ),
            sends=sends,
            receives=receives,
            batch=batch,
            rows=local_rows,
            positions=positions,
            data=torch.empty(
                (*batch, local_rows, len(selected)),
                dtype=torch.float32,
                device=control.device,
            ),
            mean=torch.empty(
                (*batch, 1, len(selected)),
                dtype=torch.float32,
                device=control.device,
            ),
        )

    prepared.local_result(allocate)
    control.exchange(
        state["receive"], state["send"], state["receives"], state["sends"]
    )

    def consume() -> tuple[Tensor, Tensor]:
        offset = 0
        for source, count in enumerate(state["receives"]):
            positions = state["positions"][source]
            width = len(positions)
            index = torch.tensor(
                positions, dtype=torch.int64, device=control.device
            )
            chunk = state["receive"][offset : offset + count]
            split = prod(state["batch"]) * state["rows"] * width
            state["data"].index_copy_(
                -1,
                index,
                chunk[:split].view(*state["batch"], state["rows"], width),
            )
            state["mean"].index_copy_(
                -1, index, chunk[split:].view(*state["batch"], 1, width)
            )
            offset += count
        return state["data"], state["mean"]

    return prepared.local_result(consume)
