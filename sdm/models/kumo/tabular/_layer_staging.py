# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Generator, Iterator, Sequence
from contextlib import contextmanager

import torch
from torch import Tensor

from sdm._attention.kv_cache import KVCacheEntry


def can_stage_layers(entries: Sequence[KVCacheEntry]) -> bool:
    """Check that replay can alternate two buffers for the whole stack."""
    if len(entries) < 2:
        return False
    expected = tuple(
        (tensor.size(), tensor.stride(), tensor.dtype)
        for tensor in entries[0]._tensors()
    )
    return all(
        all(
            tensor.device.type == "cpu" and tensor.is_pinned()
            for tensor in tensors
        )
        and tuple(
            (tensor.size(), tensor.stride(), tensor.dtype)
            for tensor in tensors
        )
        == expected
        for tensors in (tuple(entry._tensors()) for entry in entries)
    )


@contextmanager
def stage_layers(
    entries: Sequence[KVCacheEntry],
    device: torch.device,
    transfer: torch.cuda.Stream,
) -> Iterator[Iterator[KVCacheEntry]]:
    """Copy the next layer while the current layer uses its own buffers."""
    compute = torch.cuda.current_stream(device)
    finished: list[torch.cuda.Event | None] = [None, None]

    with torch.cuda.stream(transfer):
        slots = [
            [
                torch.empty_like(tensor, device=device)
                for tensor in entries[0]._tensors()
            ]
            for _ in range(2)
        ]
    for slot in slots:
        for tensor in slot:
            tensor.record_stream(compute)

    def copy_layer(index: int) -> tuple[KVCacheEntry, torch.cuda.Event]:
        slot = index % 2
        destinations = iter(slots[slot])

        def copy_tensor(source: Tensor) -> Tensor:
            return next(destinations).copy_(source, non_blocking=True)

        if previous := finished[slot]:
            transfer.wait_event(previous)
        with torch.cuda.stream(transfer):
            staged = entries[index]._apply_tensor(copy_tensor)
            ready = transfer.record_event()
        return staged, ready

    def replay() -> Generator[KVCacheEntry, None, None]:
        pending = copy_layer(0)
        for index in range(len(entries)):
            staged, ready = pending
            compute.wait_event(ready)
            if index + 1 < len(entries):
                pending = copy_layer(index + 1)
            yield staged
            finished[index % 2] = compute.record_event()

    iterator = replay()
    try:
        yield iterator
    except BaseException:
        transfer.synchronize()
        raise
    finally:
        iterator.close()
