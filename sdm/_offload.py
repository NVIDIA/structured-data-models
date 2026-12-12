# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Row passes over activations in host memory that exceed device memory."""

import itertools
import math
from collections.abc import Callable, Iterator, Sequence
from typing import Self, TypeAlias, cast

import torch
from torch import Tensor

from sdm._memory import rows_per_chunk as _rows_per_chunk
from sdm._memory import set_pinned_max_round_threshold
from sdm.cache import KVCacheEntry
from sdm.nn import InducedTransformerBlock
from sdm.nn.attention import _AttentionState, _new_like


class _HostWorkspace:
    r"""Host memory that an offloaded call lends to :func:`run_passes`.

    Args:
        device: The device that computes on the rows.
    """

    def __init__(self, device: torch.device) -> None:
        self._pin_memory = device.type == "cuda"
        self._buffer: Tensor | None = None
        self._load_stream: torch.cuda.Stream | None = None
        self._store_stream: torch.cuda.Stream | None = None
        if self._pin_memory:
            set_pinned_max_round_threshold(mb=1)
            self._load_stream = torch.cuda.Stream(device)
            self._store_stream = torch.cuda.Stream(device)

    def close(self) -> None:
        r"""Free the host memory."""
        if self._buffer is None:
            return
        self._buffer = None
        if self._pin_memory and hasattr(torch.accelerator, "empty_host_cache"):
            torch.accelerator.empty_host_cache()

    def _borrow(self, numel: int, dtype: torch.dtype) -> Tensor:  # [numel]
        nbytes = numel * dtype.itemsize
        if self._buffer is not None and self._buffer.numel() < nbytes:
            self.close()
        if self._buffer is None:
            self._buffer = torch.empty(
                nbytes,
                dtype=torch.uint8,
                pin_memory=self._pin_memory,
            )
        return self._buffer[:nbytes].view(dtype)


_NUM_SLOTS = 3


class _OffloadedTensor:
    def __init__(
        self,
        rows: int,
        row_shape: tuple[int, ...],
        *,
        dtype: torch.dtype,
        device: torch.device,
        workspace: _HostWorkspace,
        rows_per_chunk: int,
    ) -> None:
        num_chunks = -(-rows // rows_per_chunk)
        num_slots = min(num_chunks, _NUM_SLOTS)

        self._rows = rows
        self._rows_per_chunk = rows_per_chunk
        self._slots = torch.empty(
            size=(num_slots, min(rows, rows_per_chunk), *row_shape),
            dtype=dtype,
            device=device,
        )

        self._load_stream = workspace._load_stream
        self._store_stream = workspace._store_stream
        self._loaded: list[torch.cuda.Event] = []
        self._freed: list[torch.cuda.Event] = []
        if self._load_stream is not None:
            self._loaded = [torch.cuda.Event() for _ in range(num_slots)]
            self._freed = [torch.cuda.Event() for _ in range(num_slots)]

        self._host = workspace._borrow(rows * math.prod(row_shape), dtype)
        self._host = self._host.view(rows, *row_shape)

    def chunks(
        self,
        *,
        load: bool,
        store: bool,
    ) -> Iterator[tuple[slice, Tensor]]:
        num_chunks = -(-self._rows // self._rows_per_chunk)

        compute: torch.cuda.Stream | None = None
        if self._load_stream is not None and self._store_stream is not None:
            compute = torch.cuda.current_stream(self._slots.device)
            compute.wait_stream(self._load_stream)
            self._load_stream.wait_stream(compute)
            self._load_stream.wait_stream(self._store_stream)

        if load and num_chunks > 0:
            self._load(0)

        for i in range(num_chunks):
            slot = i % len(self._slots)
            if load and i + 1 < num_chunks:
                self._load(i + 1)
            if compute is not None:
                ready = self._loaded[slot] if load else self._freed[slot]
                compute.wait_event(ready)

            rows = self._chunk_rows(i)
            yield rows, self._slots[slot, : rows.stop - rows.start]

            if store:
                self._store(i, compute)
            elif compute is not None:
                self._freed[slot].record(compute)

    def close(self) -> None:
        if self._load_stream is not None and self._store_stream is not None:
            self._load_stream.synchronize()
            self._store_stream.synchronize()
        del self._host, self._slots

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def _chunk_rows(self, chunk: int) -> slice:
        start = chunk * self._rows_per_chunk
        return slice(start, min(start + self._rows_per_chunk, self._rows))

    def _load(self, chunk: int) -> None:
        rows, slot = self._chunk_rows(chunk), chunk % len(self._slots)
        target = self._slots[slot, : rows.stop - rows.start]
        if self._load_stream is None:
            target.copy_(self._host[rows])
            return

        with torch.cuda.stream(self._load_stream):
            self._load_stream.wait_event(self._freed[slot])
            target.copy_(self._host[rows], non_blocking=True)
            self._loaded[slot].record(self._load_stream)

    def _store(self, chunk: int, compute: torch.cuda.Stream | None) -> None:
        rows, slot = self._chunk_rows(chunk), chunk % len(self._slots)
        source = self._slots[slot, : rows.stop - rows.start]
        if self._store_stream is None or compute is None:
            self._host[rows].copy_(source)
            return

        self._store_stream.wait_stream(compute)
        with torch.cuda.stream(self._store_stream):
            self._host[rows].copy_(source, non_blocking=True)
            self._freed[slot].record(self._store_stream)


#: Per-row work on one chunk of rows, in place.
_RowStep: TypeAlias = Callable[[tuple[int, ...], slice, Tensor], None]

#: An induced column block and the slice of tokens that holds its keys.
_ColumnStep: TypeAlias = tuple[InducedTransformerBlock, slice]


def run_passes(
    program: Sequence[_RowStep | _ColumnStep],
    *,
    batch_shape: tuple[int, ...],
    rows: int,
    context_rows: int,
    row_shape: tuple[int, ...],
    dtype: torch.dtype,
    device: torch.device,
    workspace: _HostWorkspace,
    return_key_value: bool = False,
    rows_per_chunk: int | None = None,
) -> list[KVCacheEntry]:
    r"""Runs row and column steps with context rows on host.

    Args:
        program: Row and column steps in execution order.
        batch_shape: The leading dims that run one index at a time.
        rows: The number of rows, context rows first.
        context_rows: The number of context rows.
        row_shape: The shape of one row's tokens.
        dtype: The dtype of the tokens.
        device: The device that computes.
        workspace: The host memory of the call.
        return_key_value: Whether to return the keys and values of the column
            steps.
        rows_per_chunk: The maximum number of rows per chunk.
    """
    columns: list[_ColumnStep] = []
    passes: list[list[_RowStep]] = [[]]
    for item in program:
        if isinstance(item, tuple):
            columns.append(cast(_ColumnStep, item))
            passes.append([])
        else:
            passes[-1].append(item)
    L = len(columns)

    if rows_per_chunk is None:
        rows_per_chunk = _rows_per_chunk(
            rows=rows,
            row_bytes=math.prod(row_shape) * dtype.itemsize,
            device=device,
        )
    buffer = torch.empty(
        (min(rows_per_chunk, rows - context_rows), *row_shape),
        dtype=dtype,
        device=device,
    )  # [N, *row_shape]

    stacked: list[KVCacheEntry] = []
    with _OffloadedTensor(
        rows=context_rows,
        row_shape=row_shape,
        dtype=dtype,
        device=device,
        workspace=workspace,
        rows_per_chunk=rows_per_chunk,
    ) as table:
        for index in itertools.product(*map(range, batch_shape)):
            entries: list[KVCacheEntry] = []
            for p, steps in enumerate(passes):
                state: _AttentionState | None = None
                for chunk_rows, tokens in table.chunks(
                    load=p > 0,
                    store=p < L,
                ):
                    if p > 0:
                        _apply_column_step(
                            columns[p - 1], tokens, entries[p - 1]
                        )
                    for step in steps:
                        step(index, chunk_rows, tokens)
                    if p < L:
                        block, token_slice = columns[p]
                        chunk = block._accumulate(
                            key_value=_columns(tokens, token_slice),
                            key_len=context_rows,
                            batch_size_limit="auto",
                        )  # [*lead, T, M, Hq, D // Hq]
                        state = chunk if state is None else state.merge(chunk)
                if p < L:
                    assert state is not None
                    entries.append(
                        columns[p][0]._finish(
                            state,
                            return_key_value=return_key_value or "temporary",
                        )
                    )

            for start in range(context_rows, rows, rows_per_chunk):
                chunk_rows = slice(start, min(start + rows_per_chunk, rows))
                tokens = buffer[: chunk_rows.stop - start]
                for p, steps in enumerate(passes):
                    if p > 0:
                        _apply_column_step(
                            columns[p - 1], tokens, entries[p - 1]
                        )
                    for step in steps:
                        step(index, chunk_rows, tokens)

            if return_key_value:
                if not stacked:
                    stacked = [
                        entry._apply_tensor(
                            lambda t: _new_like(
                                t[None], math.prod(batch_shape)
                            ).view(*batch_shape, *t.size())
                        )
                        for entry in entries
                    ]
                for full, entry in zip(stacked, entries, strict=True):
                    for tensor, part in zip(
                        full._tensors(), entry._tensors(), strict=True
                    ):
                        tensor[index] = part

    return stacked


def _columns(tokens: Tensor, token_slice: slice) -> Tensor:
    # [N, *lead, T_all, D] -> [*lead, T, N, D]
    return tokens[..., token_slice, :].movedim(0, -2)


def _apply_column_step(
    step: _ColumnStep,
    tokens: Tensor,
    entry: KVCacheEntry,
) -> None:
    block, token_slice = step
    keys = _columns(tokens, token_slice)  # [*lead, T, N, D]
    block(query=keys, key_value=entry, batch_size_limit="auto", out=keys)
