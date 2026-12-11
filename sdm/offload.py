# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host memory for tensors that exceed device memory."""

import math
from collections.abc import Iterator
from typing import Self

import torch
from torch import Tensor

from sdm._memory import rows_per_chunk as _rows_per_chunk
from sdm._memory import set_pinned_max_round_threshold


class HostWorkspace:
    r"""Host memory that a call lends to its :class:`OffloadedTensor` objects.

    Args:
        device: The device of the tensors that borrow the memory.
    """

    def __init__(self, device: torch.device) -> None:
        self._pin_memory = device.type == "cuda"
        self._buffer: Tensor | None = None
        self._borrowed = False
        if self._pin_memory:
            set_pinned_max_round_threshold(mb=1)

    def close(self) -> None:
        r"""Free the host memory."""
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
                "The host workspace lends its memory to one offloaded tensor "
                "at a time"
            )
        nbytes = numel * dtype.itemsize
        if self._buffer is not None and self._buffer.numel() < nbytes:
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


class OffloadedTensor:
    r"""A host-memory tensor that a device processes in chunks of rows.

    Args:
        rows: The number of rows.
        row_shape: The shape of each row.
        dtype: The data type.
        device: The device that computes on chunks.
        workspace: The host memory to borrow.
        rows_per_chunk: The maximum number of rows per chunk.
    """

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
        self._loaded: list[torch.cuda.Event] = []
        self._freed: list[torch.cuda.Event] = []
        if device.type == "cuda":
            self._load_stream = torch.cuda.Stream(device)
            self._store_stream = torch.cuda.Stream(device)
            self._loaded = [torch.cuda.Event() for _ in range(num_slots)]
            self._freed = [torch.cuda.Event() for _ in range(num_slots)]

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
        r"""Iterate over ``(rows, chunk)`` pairs on the device.

        Args:
            load: Whether to load the rows of each chunk.
            store: Whether to store each chunk back to host memory.
        """
        self._check_open()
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


__all__ = [
    "HostWorkspace",
    "OffloadedTensor",
]
