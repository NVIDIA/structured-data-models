# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import itertools
from typing import cast

import pytest
import torch
from torch import Tensor

from sdm.cache import KVCacheEntry
from sdm.models._offload import (
    _ColumnStep,
    _HostWorkspace,
    _OffloadedTensor,
    _RowStep,
    run_passes,
)
from sdm.nn import InducedTransformerBlock, RMSNorm, TransformerBlock
from sdm.testing import onlyCUDA, withCUDA


@onlyCUDA
def test_offloaded_tensor_delayed_compute() -> None:
    device = torch.device("cuda", torch.cuda.current_device())
    values = torch.randint(-100, 100, (50, 8), device=device).float()
    out = torch.empty_like(values)

    workspace = _HostWorkspace(device)
    with _OffloadedTensor(
        rows=50,
        row_shape=(8,),
        dtype=torch.float32,
        device=device,
        workspace=workspace,
        rows_per_chunk=2,
    ) as offloaded:
        sync_debug_mode = torch.cuda.get_sync_debug_mode()
        torch.cuda.set_sync_debug_mode("error")
        try:
            for rows, chunk in offloaded.chunks(load=False, store=True):
                torch.cuda._sleep(1_000_000)
                chunk.copy_(values[rows])
            for _ in range(3):
                for _, chunk in offloaded.chunks(load=True, store=True):
                    torch.cuda._sleep(1_000_000)
                    chunk.add_(1)
            for rows, chunk in offloaded.chunks(load=True, store=False):
                torch.cuda._sleep(1_000_000)
                out[rows] = 2 * chunk
                chunk.zero_()
        finally:
            torch.cuda.set_sync_debug_mode(sync_debug_mode)
    workspace.close()

    assert torch.equal(out, 2 * (values + 3))


@withCUDA
def test_offload_tall_columns(device: torch.device) -> None:
    # A two-row chunk is smaller than a single column of the context.
    x = torch.randn(17, 5, 8, device=device)
    out = torch.empty_like(x)
    workspace = _HostWorkspace(device)
    with _OffloadedTensor(
        rows=x.size(0),
        row_shape=(5, 8),
        dtype=x.dtype,
        device=device,
        workspace=workspace,
        rows_per_chunk=2,
        column_major=True,
    ) as table:
        for columns, chunk in table.chunks(
            load=False, store=True, columns=slice(None)
        ):
            chunk.copy_(x[:, columns])
        for rows, chunk in table.chunks(load=True, store=False):
            out[rows] = chunk
    workspace.close()

    torch.testing.assert_close(out, x)


def _induced_block(device: torch.device) -> InducedTransformerBlock:
    def transformer_block() -> TransformerBlock:
        return TransformerBlock(
            channels=16,
            num_query_heads=2,
            mlp=torch.nn.Linear(16, 16, device=device),
            query_norm=RMSNorm(16, device=device),
            key_value_norm=RMSNorm(16, device=device),
            device=device,
        )

    module = InducedTransformerBlock(
        channels=16,
        num_inducing_points=3,
        inducing_block=transformer_block(),
        output_block=transformer_block(),
        device=device,
    )
    for param in module.parameters():
        torch.nn.init.normal_(param, std=0.5)
    return module


def _dense(
    program: list[_RowStep | _ColumnStep],
    batch_shape: tuple[int, ...],
    rows: int,
    context_rows: int,
    row_shape: tuple[int, ...],
    device: torch.device,
) -> list[KVCacheEntry]:  # [*B, T, M, H, D // H] per column step
    entries: list[list[KVCacheEntry]] = []
    for index in itertools.product(*map(range, batch_shape)):
        entries.append([])
        tokens = torch.empty(rows, *row_shape, device=device)
        for item in program:
            if not isinstance(item, tuple):
                item(index, slice(0, rows), tokens)
                continue
            block, token_slice = cast(_ColumnStep, item)
            keys = tokens[..., token_slice, :].movedim(0, -2)  # [T, R, D]
            context = keys[..., :context_rows, :]
            _, entry = block(
                query=context[..., :0, :],
                key_value=context,
                return_key_value=True,
            )
            keys.copy_(block(query=keys, key_value=context))
            entries[-1].append(entry)
    return [
        KVCacheEntry(
            key=torch.stack([e.key for e in step]).view(
                *batch_shape, *step[0].key.size()
            ),
            value=torch.stack([e.value for e in step]).view(
                *batch_shape, *step[0].value.size()
            ),
        )
        for step in zip(*entries, strict=True)
    ]


@withCUDA
@pytest.mark.parametrize(
    ("grouped", "batch_shape", "rows_per_chunk"),
    [
        (False, (2,), 3),
        (False, (2,), None),
        (True, (1,), 1),
        (True, (1,), 3),
        (True, (2,), 3),
        (True, (1,), None),
    ],
)
@torch.no_grad()
def test_run_passes(
    device: torch.device,
    grouped: bool,
    batch_shape: tuple[int, ...],
    rows_per_chunk: int | None,
) -> None:
    # A one-row slot needs extra space for a column. A three-row slot
    # holds three columns and leaves a short final chunk in both passes.
    row_shape = (11, 16)
    context_rows = 12 if rows_per_chunk == 1 else 10
    rows = context_rows + 5
    x = torch.randn(*batch_shape, rows, 10, 16, device=device)
    mlp = torch.nn.Linear(16, 16, device=device)
    out = x.new_empty(*batch_shape, rows, 1, 16)

    def embed(
        index: tuple[int, ...],
        rows: slice,
        tokens: Tensor,
        columns: slice = slice(None),
    ) -> None:
        if columns.start is None:
            tokens = tokens[:, 1:]
        tokens.copy_(x[index][rows, columns])

    def update(index: tuple[int, ...], rows: slice, tokens: Tensor) -> None:
        tokens[:, 0] = tokens[:, 1:].mean(dim=1)
        tokens += mlp(tokens)

    def readout(index: tuple[int, ...], rows: slice, tokens: Tensor) -> None:
        out[index][rows] = tokens[:, :1, :]

    program: list[_RowStep | _ColumnStep] = [
        embed,
        (_induced_block(device), slice(1, None)),
        (_induced_block(device), slice(1, None)),
        (_induced_block(device), slice(1, None)),
        update,
        (_induced_block(device), slice(None)),
        (_induced_block(device), slice(None)),
        readout,
    ]
    expected_entries = _dense(
        program,
        batch_shape=batch_shape,
        rows=rows,
        context_rows=context_rows,
        row_shape=row_shape,
        device=device,
    )
    expected = out.clone()
    out.fill_(torch.nan)

    workspace = _HostWorkspace(device)
    entries = run_passes(
        program=program,
        batch_shape=batch_shape,
        rows=rows,
        context_rows=context_rows,
        row_shape=row_shape,
        dtype=torch.float32,
        device=device,
        workspace=workspace,
        return_key_value=True,
        rows_per_chunk=rows_per_chunk,
        embed_columns=embed if grouped else None,
    )
    workspace.close()

    torch.testing.assert_close(
        actual=out, expected=expected, rtol=1e-4, atol=1e-4
    )
    torch.testing.assert_close(
        actual=[(entry.key, entry.value) for entry in entries],
        expected=[(entry.key, entry.value) for entry in expected_entries],
        rtol=1e-4,
        atol=1e-4,
    )
