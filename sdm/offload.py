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


class HostWorkspace:
    r"""Host memory that one offloaded call lends to its :func:`run_passes`
    calls, one at a time.

    The workspace keeps one buffer, which grows to the largest token table and
    is pinned when ``device`` is a CUDA device. :meth:`close` frees it.

    Args:
        device: The device that computes on the rows.
    """  # noqa: D205

    def __init__(self, device: torch.device) -> None:
        self._pin_memory = device.type == "cuda"
        self._buffer: Tensor | None = None
        self._borrowed = False
        if self._pin_memory:
            # Avoid rounding large buffers up to a power of two:
            set_pinned_max_round_threshold(mb=1)

    def close(self) -> None:
        r"""Free the buffer and the unused cached pinned host memory."""
        if self._buffer is None:
            return
        self._buffer = None
        if self._pin_memory and hasattr(torch.accelerator, "empty_host_cache"):
            torch.accelerator.empty_host_cache()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def _borrow(self, numel: int, dtype: torch.dtype) -> Tensor:  # [numel]
        if self._borrowed:
            raise RuntimeError(
                "The host workspace lends its memory to one token table at a "
                "time"
            )
        nbytes = numel * dtype.itemsize
        if self._buffer is not None and self._buffer.numel() < nbytes:
            # Freed pinned memory stays cached, so free the smaller buffer
            # before pinning a larger one:
            self.close()
        if self._buffer is None:
            try:
                self._buffer = torch.empty(
                    nbytes,
                    dtype=torch.uint8,
                    pin_memory=self._pin_memory,
                )
            except RuntimeError as error:
                error.add_note(
                    f"Offloading needs {nbytes / 2**30:.1f} GiB of free host "
                    "memory."
                )
                raise
        self._borrowed = True
        return self._buffer[:nbytes].view(dtype)

    def _release(self) -> None:
        self._borrowed = False


class _OffloadedTensor:
    # A tensor of shape `[rows, *row_shape]` in host memory that a device
    # processes in chunks of rows through three device buffers. On CUDA
    # devices, the next chunk loads and the previous chunk stores on side
    # streams while the current stream computes. It is uninitialized until a
    # pass stores its rows. `close` waits for pending copies and returns the
    # host memory to `workspace`.

    _num_slots = 3

    def __init__(
        self,
        rows: int,
        row_shape: tuple[int, ...],
        *,
        dtype: torch.dtype,
        device: torch.device,
        workspace: HostWorkspace,
        rows_per_chunk: int | None = None,
    ) -> None:
        numel = math.prod(row_shape)
        if rows_per_chunk is None:
            rows_per_chunk = _rows_per_chunk(
                rows=rows,
                row_bytes=numel * dtype.itemsize,
                device=device,
            )
        num_chunks = -(-rows // rows_per_chunk)
        num_slots = min(num_chunks, self._num_slots)

        self._rows = rows
        self._rows_per_chunk = rows_per_chunk
        self._slots = torch.empty(
            size=(num_slots, min(rows, rows_per_chunk), *row_shape),
            dtype=dtype,
            device=device,
        )

        self._load_stream: torch.cuda.Stream | None = None
        self._store_stream: torch.cuda.Stream | None = None
        # Per slot: its load completed, and its previous chunk is done with it.
        self._loaded: list[torch.cuda.Event] = []
        self._freed: list[torch.cuda.Event] = []
        if device.type == "cuda":
            self._load_stream = torch.cuda.Stream(device)
            self._store_stream = torch.cuda.Stream(device)
            self._loaded = [torch.cuda.Event() for _ in range(num_slots)]
            self._freed = [torch.cuda.Event() for _ in range(num_slots)]

        # Borrow last, so that a failed allocation does not keep the borrow:
        self._workspace = workspace
        self._host = workspace._borrow(rows * numel, dtype)
        self._host = self._host.view(rows, *row_shape)
        self._closed = False

    def chunks(
        self,
        *,
        load: bool = True,
        store: bool = True,
    ) -> Iterator[tuple[slice, Tensor]]:
        r"""Iterate over the rows in chunks on the device.

        Yields ``(rows, chunk)`` pairs in row order, where ``chunk`` is a
        writable device tensor of shape ``[N, *row_shape]`` that holds the
        ``N`` rows selected by ``rows``. Chunks reuse the device buffers, so
        only the current chunk is valid. Run one pass at a time; on CUDA
        devices, compute on the stream that is current when the pass starts.

        Args:
            load: Whether to load the rows of each chunk. If ``False``, chunks
                are uninitialized.
            store: Whether to store each chunk once the next chunk is
                requested. If ``False``, writes to chunks are discarded.
        """
        self._check_open()
        num_chunks = -(-self._rows // self._rows_per_chunk)

        compute: torch.cuda.Stream | None = None
        if self._load_stream is not None and self._store_stream is not None:
            compute = torch.cuda.current_stream(self._slots.device)
            # Order this pass after the copies and computations of earlier
            # passes, also of passes that ended early:
            compute.wait_stream(self._load_stream)
            self._load_stream.wait_stream(compute)
            self._load_stream.wait_stream(self._store_stream)

        if load and num_chunks > 0:
            self._load(0)

        for i in range(num_chunks):
            slot = i % len(self._slots)
            if load and i + 1 < num_chunks:
                self._load(i + 1)  # Prefetch.
            if compute is not None:
                ready = self._loaded[slot] if load else self._freed[slot]
                compute.wait_event(ready)

            rows = self._chunk_rows(i)
            yield rows, self._slots[slot, : rows.stop - rows.start]
            self._check_open()

            if store:
                self._store(i, compute)
            elif compute is not None:
                self._freed[slot].record(compute)

    def close(self) -> None:
        r"""Wait for pending copies and return the host memory."""
        if self._closed:
            return
        self._closed = True

        if self._load_stream is not None and self._store_stream is not None:
            self._load_stream.synchronize()
            self._store_stream.synchronize()
        del self._host, self._slots
        self._workspace._release()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def _check_open(self) -> None:
        if self._closed:
            raise RuntimeError("The offloaded tensor is closed")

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


#: Per-row work on one chunk of rows, in place: ``fn(index, rows, tokens)``.
Step: TypeAlias = Callable[[tuple[int, ...], slice, Tensor], None]

#: A column site: an induced block and the slice of the token dim that holds
#: its keys.
Site: TypeAlias = tuple[InducedTransformerBlock, slice]


def run_passes(
    program: Sequence[Step | Site],
    *,
    batch_shape: tuple[int, ...],
    rows: int,
    context_rows: int,
    row_shape: tuple[int, ...],
    dtype: torch.dtype,
    device: torch.device,
    workspace: HostWorkspace,
    return_key_value: bool = False,
    rows_per_chunk: int | None = None,
) -> list[KVCacheEntry] | None:
    r"""Runs a program of per-row steps and induced column sites with the
    context rows in host memory.

    The context rows take one pass per site, plus one, over a token table in
    host memory. Each pass applies the previous site, runs the steps up to the
    next site and folds the rows into that site's summary. Query rows then run
    the whole program one device chunk at a time. Inference only.

    Args:
        program: Steps and sites in execution order, starting with the step
            that embeds the rows. A step ``fn(index, rows, tokens)`` receives
            the index into ``batch_shape``, the chunk's rows as a slice of
            ``range(rows)`` and the chunk's tokens of shape
            ``[N, *row_shape]``. It works per row and in place, and writes
            anything it keeps into its own tensors. A site
            ``(block, token_slice)`` applies ``block`` in place to the keys
            ``tokens[..., token_slice, :]``, with the rows moved before the
            channels, of shape ``[*lead, T, N, D]``, where ``lead`` are the
            dims of ``row_shape`` before the token dim.
        batch_shape: The leading dims ``B`` of the input, such as estimators
            or class codes, which run one index at a time.
        rows: The number of rows, context rows first.
        context_rows: The number of context rows. Only these fold into the
            summaries of sites. No chunk mixes context and query rows.
        row_shape: The shape of one row's tokens, with tokens at dim -2 and
            channels at dim -1.
        dtype: The dtype of the tokens.
        device: The device that computes.
        workspace: The host memory of the call.
        return_key_value: Whether to return the keys and values of sites.
        rows_per_chunk: The maximum number of rows per chunk. If ``None``,
            chunks hold at most 256 MiB and, on CUDA devices, a small share of
            device memory.

    Returns:
        If ``return_key_value``, one :class:`~sdm.cache.KVCacheEntry` per site
        of shape ``[*B, *lead, T, M, Hkv, D // Hq]``, in the memory layout of
        ``InducedTransformerBlock.forward(..., return_key_value=True)``.
        Otherwise ``None``.
    """  # noqa: D205
    sites: list[Site] = []
    passes: list[list[Step]] = [[]]  # Steps between sites.
    for item in program:
        if isinstance(item, tuple):
            sites.append(cast(Site, item))
            passes.append([])
        else:
            passes[-1].append(item)
    if not passes[0]:
        # Pass 0 starts from uninitialized rows.
        raise ValueError("The program must start with a step")
    L = len(sites)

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
                        _apply_site(sites[p - 1], tokens, entries[p - 1])
                    for step in steps:
                        step(index, chunk_rows, tokens)
                    if p < L:
                        block, token_slice = sites[p]
                        state = block._partial_induce(
                            key_value=_keys(tokens, token_slice),
                            state=state,
                            key_len=context_rows,
                            batch_size_limit="auto",
                        )  # [*lead, T, M, Hq, D // Hq]
                if p < L:
                    assert state is not None
                    entries.append(
                        sites[p][0]._finish_induce(
                            state,
                            return_key_value=return_key_value or "temporary",
                        )
                    )

            for start in range(context_rows, rows, rows_per_chunk):
                chunk_rows = slice(start, min(start + rows_per_chunk, rows))
                tokens = buffer[: chunk_rows.stop - start]
                for p, steps in enumerate(passes):
                    if p > 0:
                        _apply_site(sites[p - 1], tokens, entries[p - 1])
                    for step in steps:
                        step(index, chunk_rows, tokens)

            if return_key_value:
                if not stacked:
                    # Keep the memory layout of quantized keys and values:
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

    return stacked if return_key_value else None


def _keys(tokens: Tensor, token_slice: slice) -> Tensor:
    # [N, *lead, T_all, D] -> [*lead, T, N, D]
    return tokens[..., token_slice, :].movedim(0, -2)


def _apply_site(site: Site, tokens: Tensor, entry: KVCacheEntry) -> None:
    block, token_slice = site
    keys = _keys(tokens, token_slice)  # [*lead, T, N, D]
    block(query=keys, key_value=entry, batch_size_limit="auto", out=keys)


__all__ = [
    "HostWorkspace",
    "Step",
    "Site",
    "run_passes",
]
