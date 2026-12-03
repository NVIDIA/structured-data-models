# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import math
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import ClassVar, Self

import torch
from torch import Tensor


class HostWorkspace:
    r"""Host memory that one call lends to its :class:`OffloadedTensor`
    objects, one at a time.

    The workspace keeps one buffer that grows to the largest request. The
    buffer is pinned when ``device`` is a CUDA device.

    Args:
        device: The device that borrowers copy host memory to and from.
    """  # noqa: D205

    def __init__(self, device: torch.device) -> None:
        self._pin_memory = device.type == "cuda"
        self._buffer: Tensor | None = None
        self._borrowed = False

    def borrow(self, numel: int, dtype: torch.dtype) -> Tensor:
        r"""Borrow host memory until the next :meth:`release`.

        Args:
            numel: The number of elements.
            dtype: The data type of the elements.

        Returns:
            An uninitialized host tensor with shape ``[numel]``.
        """
        assert not self._borrowed, "The host workspace is already borrowed"
        nbytes = numel * dtype.itemsize
        if self._buffer is not None and self._buffer.numel() < nbytes:
            # Freed pinned memory stays cached, so unpin the smaller buffer
            # before pinning a larger one:
            self.close()
        if self._buffer is None:
            self._buffer = torch.empty(
                size=(nbytes,),
                dtype=torch.uint8,
                pin_memory=self._pin_memory,
            )
        self._borrowed = True
        return self._buffer[:nbytes].view(dtype)

    def release(self) -> None:
        r"""End the borrow of the last :meth:`borrow` call."""
        self._borrowed = False

    def close(self) -> None:
        r"""Free the buffer and the unused cached pinned host memory.

        The cache belongs to the whole process, not just to this workspace,
        so a workspace that never lent memory leaves it as is.
        """
        if self._buffer is None:
            return
        self._buffer = None
        if self._pin_memory and hasattr(torch.accelerator, "empty_host_cache"):
            torch.accelerator.empty_host_cache()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


_active_workspace: ContextVar[HostWorkspace | None] = ContextVar(
    "active_workspace", default=None
)


def active_workspace() -> HostWorkspace | None:
    r"""Returns the workspace of the innermost :func:`open_workspace` block.

    Returns ``None`` outside of these blocks.
    """
    return _active_workspace.get()


@contextmanager
def open_workspace(device: torch.device) -> Iterator[HostWorkspace]:
    r"""Opens a :class:`HostWorkspace` that is active until the block exits.

    The workspace is closed on exit.

    Args:
        device: The device that borrowers copy host memory to and from.
    """
    with HostWorkspace(device) as workspace:
        token = _active_workspace.set(workspace)
        try:
            yield workspace
        finally:
            _active_workspace.reset(token)


class OffloadedTensor:
    r"""A tensor of shape ``[rows, *row_shape]`` in host memory that a device
    processes in chunks of rows.

    Its first ``resident_rows`` rows stay on ``device``; the other rows live
    in host memory and pass through up to :attr:`num_slots` device buffers.
    On CUDA devices, the next chunk loads and the previous chunk stores on
    side streams while the current stream computes on the current chunk.

    The tensor is uninitialized until a pass of :meth:`chunks` stores its
    rows. :meth:`close` waits for pending copies and frees its memory.

    Args:
        rows: The number of rows.
        row_shape: The shape of each row.
        dtype: The data type of the rows.
        device: The device that computes on chunks.
        rows_per_chunk: The maximum number of rows per chunk.
        resident_rows: The number of leading rows kept on ``device``. Capped
            at ``rows``.
        workspace: A workspace for ``device`` to borrow host memory from. If
            ``None``, the tensor allocates its own host memory.
    """  # noqa: D205

    #: The number of device buffers of non-resident chunks: one loads, one
    #: computes and one stores.
    num_slots: ClassVar[int] = 3

    def __init__(
        self,
        rows: int,
        row_shape: tuple[int, ...],
        *,
        dtype: torch.dtype,
        device: torch.device,
        rows_per_chunk: int,
        resident_rows: int = 0,
        workspace: HostWorkspace | None = None,
    ) -> None:
        resident_rows = min(resident_rows, rows)
        host_rows = rows - resident_rows
        num_chunks = -(-host_rows // rows_per_chunk)
        num_slots = min(num_chunks, self.num_slots)

        self._rows = rows
        self._rows_per_chunk = rows_per_chunk
        self._resident = torch.empty(
            size=(resident_rows, *row_shape),
            dtype=dtype,
            device=device,
        )
        self._slots = torch.empty(
            size=(num_slots, min(host_rows, rows_per_chunk), *row_shape),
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
        self._owns_workspace = workspace is None
        self._workspace = workspace or HostWorkspace(device)
        self._host = self._workspace.borrow(
            numel=host_rows * math.prod(row_shape),
            dtype=dtype,
        ).view(host_rows, *row_shape)
        self._closed = False

    def chunks(
        self,
        *,
        load: bool = True,
        store: bool = True,
    ) -> Iterator[tuple[slice, Tensor]]:
        r"""Iterate over the rows in chunks on the device.

        Yields ``(rows, chunk)`` pairs in row order, where ``chunk`` is a
        writable device tensor with shape ``[N, *row_shape]`` that holds the
        ``N`` rows selected by ``rows``. Chunks never mix resident and other
        rows. Chunks of resident rows are views of the resident rows, so
        writes to them always persist. Other chunks reuse the device buffers,
        so only the current chunk is valid. Run one pass at a time; on CUDA
        devices, compute on the stream that is current when the pass starts.

        Args:
            load: Whether to load the rows of each non-resident chunk. If
                ``False``, these chunks are uninitialized.
            store: Whether to store each non-resident chunk once the next
                chunk is requested. If ``False``, writes to these chunks are
                discarded.
        """
        self._check_open()
        resident_rows, step = len(self._resident), self._rows_per_chunk
        num_chunks = -(-len(self._host) // step)

        compute: torch.cuda.Stream | None = None
        if self._load_stream is not None and self._store_stream is not None:
            compute = torch.cuda.current_stream(self._slots.device)
            # Order this pass after the copies and computations of earlier
            # passes, also of passes that ended early:
            compute.wait_stream(self._load_stream)
            self._load_stream.wait_stream(compute)
            self._load_stream.wait_stream(self._store_stream)

        if load and num_chunks > 0:
            self._load(0)  # Overlap with the resident chunks.

        for start in range(0, resident_rows, step):
            rows = slice(start, min(start + step, resident_rows))
            yield rows, self._resident[rows]
            self._check_open()

        for i in range(num_chunks):
            slot = i % len(self._slots)
            if load and i + 1 < num_chunks:
                self._load(i + 1)  # Prefetch.
            if compute is not None:
                ready = self._loaded[slot] if load else self._freed[slot]
                compute.wait_event(ready)

            start = resident_rows + i * step
            stop = min(start + step, self._rows)
            yield slice(start, stop), self._slots[slot, : stop - start]
            self._check_open()

            if store:
                self._store(i, compute)
            elif compute is not None:
                self._freed[slot].record(compute)

    def close(self) -> None:
        r"""Wait for pending copies and free the memory of the tensor."""
        if self._closed:
            return
        self._closed = True

        if self._load_stream is not None and self._store_stream is not None:
            self._load_stream.synchronize()
            self._store_stream.synchronize()
        del self._host, self._resident, self._slots
        self._workspace.release()
        if self._owns_workspace:
            self._workspace.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    # Helpers #################################################################

    def _check_open(self) -> None:
        if self._closed:
            raise RuntimeError("The offloaded tensor is closed")

    def _host_rows(self, chunk: int) -> slice:
        start = chunk * self._rows_per_chunk
        return slice(start, min(start + self._rows_per_chunk, len(self._host)))

    def _load(self, chunk: int) -> None:
        rows, slot = self._host_rows(chunk), chunk % len(self._slots)
        target = self._slots[slot, : rows.stop - rows.start]
        if self._load_stream is None:
            target.copy_(self._host[rows])
            return

        with torch.cuda.stream(self._load_stream):
            self._load_stream.wait_event(self._freed[slot])
            target.copy_(self._host[rows], non_blocking=True)
            self._loaded[slot].record(self._load_stream)

    def _store(self, chunk: int, compute: torch.cuda.Stream | None) -> None:
        rows, slot = self._host_rows(chunk), chunk % len(self._slots)
        source = self._slots[slot, : rows.stop - rows.start]
        if self._store_stream is None or compute is None:
            self._host[rows].copy_(source)
            return

        self._store_stream.wait_stream(compute)
        with torch.cuda.stream(self._store_stream):
            self._host[rows].copy_(source, non_blocking=True)
            self._freed[slot].record(self._store_stream)
