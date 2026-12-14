# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Row passes over activations in host memory that exceed device memory."""

import itertools
import math
from collections.abc import Callable, Iterator, Sequence
from typing import Literal, Self, TypeAlias, cast

import torch
from torch import Tensor

from sdm._memory import rows_per_chunk as _rows_per_chunk
from sdm._memory import set_pinned_max_round_threshold
from sdm.cache import KVCacheEntry
from sdm.nn import InducedTransformerBlock
from sdm.nn.attention import _new_entry_like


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


def _copy(dst: Tensor, src: Tensor, stream: torch.cuda.Stream) -> None:
    # Only a row slice of a column-major host table has gaps. Copy its
    # columns in one call without an intermediate contiguous host buffer.
    host = src if dst.is_cuda else dst
    if host.is_contiguous() or host.transpose(0, 1).is_contiguous():
        dst.copy_(src, non_blocking=True)
        return
    try:
        from cuda.bindings import runtime
    except ImportError:  # Older PyTorch CUDA wheels.
        for target, source in zip(dst.unbind(1), src.unbind(1), strict=True):
            target.copy_(source, non_blocking=True)
        return

    size = host.element_size()
    kind = runtime.cudaMemcpyKind
    (error,) = runtime.cudaMemcpy2DAsync(
        dst.data_ptr(),
        dst.stride(1) * size,
        src.data_ptr(),
        src.stride(1) * size,
        host.size(0) * host.size(2) * size,
        host.size(1),
        kind.cudaMemcpyHostToDevice
        if dst.is_cuda
        else kind.cudaMemcpyDeviceToHost,
        stream.cuda_stream,
    )
    if error != runtime.cudaError_t.cudaSuccess:
        raise RuntimeError(f"Host offloading copy failed ({error})")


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
        column_major: bool = False,
    ) -> None:
        self._rows = rows
        self._row_shape = row_shape
        self._column_major = column_major
        self._rows_per_chunk = rows_per_chunk
        capacity = min(rows, rows_per_chunk) * math.prod(row_shape)
        if column_major:
            # A group of column layers needs all context rows of one token.
            capacity = max(capacity, rows * row_shape[-1])
        num_slots = min(-(-rows // rows_per_chunk), _NUM_SLOTS)
        self._slots = torch.empty(
            (num_slots, capacity), dtype=dtype, device=device
        )
        self._load_stream = workspace._load_stream
        self._store_stream = workspace._store_stream
        self._loaded: list[torch.cuda.Event] = []
        self._freed: list[torch.cuda.Event] = []
        if self._load_stream is not None:
            self._loaded = [torch.cuda.Event() for _ in range(num_slots)]
            self._freed = [torch.cuda.Event() for _ in range(num_slots)]

        self._host: Tensor | None = None
        if rows > rows_per_chunk:
            host = workspace._borrow(rows * math.prod(row_shape), dtype)
            self._host = self._view(host, rows)

    def _view(self, data: Tensor, rows: int) -> Tensor:
        if self._column_major:
            cols, dim = self._row_shape
            return data.view(cols, rows, dim).transpose(0, 1)
        return data.view(rows, *self._row_shape)

    def _chunks(
        self, columns: slice | None
    ) -> Iterator[tuple[slice, Tensor, Tensor]]:
        assert self._host is not None
        if columns is None:
            start, end, step = 0, self._rows, self._rows_per_chunk
        else:
            start, end, _ = columns.indices(self._row_shape[0])
            step = self._slots.size(1) // (self._rows * self._row_shape[1])
        for i, offset in enumerate(range(start, end, step)):
            span = slice(offset, min(offset + step, end))
            host = self._host[span] if columns is None else self._host[:, span]
            slot = self._slots[i % len(self._slots), : host.numel()]
            if columns is None:
                chunk = self._view(slot, host.size(0))
            else:
                chunk = slot.view_as(host.transpose(0, 1)).transpose(0, 1)
            yield span, host, chunk

    def chunks(
        self,
        *,
        load: bool,
        store: bool,
        columns: slice | None = None,
    ) -> Iterator[tuple[slice, Tensor]]:
        if self._host is None:
            # The whole context fits in one slot. Keep it across passes.
            data = self._view(self._slots[0], self._rows)
            if columns is None:
                yield slice(0, self._rows), data
            else:
                start, end, _ = columns.indices(self._row_shape[0])
                yield slice(start, end), data[:, columns]
            return

        if self._load_stream is None or self._store_stream is None:
            for span, host, chunk in self._chunks(columns):
                if load:
                    chunk.copy_(host)
                yield span, chunk
                if store:
                    host.copy_(chunk)
            return

        compute = torch.cuda.current_stream(self._slots.device)
        self._load_stream.wait_stream(compute)
        self._load_stream.wait_stream(self._store_stream)

        def preload(slot: int, host: Tensor, chunk: Tensor) -> None:
            assert self._load_stream is not None
            with torch.cuda.stream(self._load_stream):
                self._load_stream.wait_event(self._freed[slot])
                _copy(chunk, host, self._load_stream)
                self._loaded[slot].record(self._load_stream)

        chunks = self._chunks(columns)
        current = next(chunks, None)
        if current is not None and load:
            preload(0, current[1], current[2])
        slot = 0
        while current is not None:
            span, host, chunk = current
            current = next(chunks, None)
            following = (slot + 1) % len(self._slots)
            if load and current is not None:
                preload(following, current[1], current[2])
            compute.wait_event(
                self._loaded[slot] if load else self._freed[slot]
            )
            yield span, chunk
            if store:
                self._store_stream.wait_stream(compute)
                with torch.cuda.stream(self._store_stream):
                    _copy(host, chunk, self._store_stream)
                    self._freed[slot].record(self._store_stream)
            else:
                self._freed[slot].record(compute)
            slot = following

    def close(self) -> None:
        if self._load_stream is not None and self._store_stream is not None:
            self._load_stream.synchronize()
            self._store_stream.synchronize()
        del self._host, self._slots

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


#: Per-row work on one chunk of rows, in place.
_RowStep: TypeAlias = Callable[[tuple[int, ...], slice, Tensor], None]

#: An induced column block and the slice of tokens that holds its keys.
_ColumnStep: TypeAlias = tuple[InducedTransformerBlock, slice]


_ColumnEmbedding: TypeAlias = Callable[
    [tuple[int, ...], slice, Tensor, slice], None
]


@torch.compiler.disable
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
    return_key_value: bool,
    rows_per_chunk: int | None = None,
    embed_columns: _ColumnEmbedding | None = None,
    key_rows: Sequence[Tensor] | None = None,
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
        embed_columns: For consecutive column layers over the same tokens,
            the first row step specialized to a slice of feature columns.
        key_rows: Context rows sampled by each grouped column layer.
    """
    if torch.is_grad_enabled():
        raise RuntimeError("Offloading requires disabled gradients")

    columns: list[_ColumnStep] = []
    passes: list[list[_RowStep]] = [[]]
    for item in program:
        if isinstance(item, tuple):
            columns.append(cast(_ColumnStep, item))
            passes.append([])
        else:
            passes[-1].append(item)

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
        column_major=embed_columns is not None,
    ) as table:
        for index in itertools.product(*map(range, batch_shape)):
            if embed_columns is not None:
                entries = _run_grouped(
                    table=table,
                    index=index,
                    columns=columns,
                    passes=passes,
                    embed=embed_columns,
                    key_rows=key_rows,
                    return_key_value=return_key_value
                    or ("temporary" if rows > context_rows else False),
                )
            else:
                entries = _run_rows(
                    table=table,
                    index=index,
                    columns=columns,
                    passes=passes,
                    return_key_value=return_key_value,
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
                if math.prod(batch_shape) == 1:
                    return [
                        entry._apply_tensor(
                            lambda t: t.view(*batch_shape, *t.size())
                        )
                        for entry in entries
                    ]
                if not stacked:
                    stacked = [
                        _new_entry_like(
                            entry, (*batch_shape, *entry.key.size()[:-3])
                        )
                        for entry in entries
                    ]
                for full, entry in zip(stacked, entries, strict=True):
                    for tensor, part in zip(
                        full._tensors(), entry._tensors(), strict=True
                    ):
                        tensor[index] = part

    return stacked


def _run_rows(
    table: _OffloadedTensor,
    index: tuple[int, ...],
    columns: list[_ColumnStep],
    passes: list[list[_RowStep]],
    return_key_value: bool,
) -> list[KVCacheEntry]:
    L = len(columns)
    entries: list[KVCacheEntry] = []
    for p, steps in enumerate(passes):
        summary: tuple[Tensor, Tensor] | None = None
        for chunk_rows, tokens in table.chunks(
            load=p > 0,
            store=p < L,
        ):
            if p > 0:
                _apply_column_step(columns[p - 1], tokens, entries[p - 1])
            for step in steps:
                step(index, chunk_rows, tokens)
            if p < L:
                block, token_slice = columns[p]
                summary = block.summarize(
                    key_value=_columns(tokens, token_slice),
                    key_len=table._rows,
                    summary=summary,
                    batch_size_limit="auto",
                )  # [*lead, T, M, Hq, D // Hq]
        if p < L:
            assert summary is not None
            entries.append(
                columns[p][0].induced_key_value(
                    summary,
                    return_key_value=return_key_value or "temporary",
                )
            )
    return entries


def _run_grouped(
    table: _OffloadedTensor,
    index: tuple[int, ...],
    columns: list[_ColumnStep],
    passes: list[list[_RowStep]],
    embed: _ColumnEmbedding,
    key_rows: Sequence[Tensor] | None,
    return_key_value: bool | Literal["temporary"],
) -> list[KVCacheEntry]:
    # Each feature column is independent until the next row step. Run
    # consecutive layers on it while all of its context rows are resident.
    entries: list[KVCacheEntry] = []
    start = 0
    for end in range(1, len(passes)):
        if not passes[end] and end < len(columns):
            continue
        tokens = columns[start][1]
        first, stop, _ = tokens.indices(table._row_shape[0])
        for span, chunk in table.chunks(
            load=start > 0, store=True, columns=tokens
        ):
            offset = span.start - first
            if start == 0:
                embed(
                    index,
                    slice(0, chunk.size(0)),
                    chunk,
                    slice(offset, span.stop - first),
                )
            cells = chunk.transpose(0, 1)  # [N, R, D]
            for j in range(start, end):
                block = columns[j][0]
                result = block(
                    query=cells,
                    key_value=None
                    if key_rows is None
                    else cells[:, key_rows[j]],
                    return_key_value=return_key_value,
                    batch_size_limit="auto",
                    out=cells,
                )
                if isinstance(result, tuple):
                    entry = result[1]
                    if span.start == first and span.stop == stop:
                        entries.append(entry)
                        continue
                    if offset == 0:
                        entries.append(_new_entry_like(entry, (stop - first,)))
                    for full, part in zip(
                        entries[j]._tensors(), entry._tensors(), strict=True
                    ):
                        full[offset : offset + chunk.size(1)] = part

        for rows, chunk in table.chunks(load=True, store=end < len(columns)):
            for step in passes[end]:
                step(index, rows, chunk)
        start = end
    return entries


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
