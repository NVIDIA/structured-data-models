# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os

import torch
from torch.fx.experimental.symbolic_shapes import statically_known_true


def _split_tensor(
    tensor: torch.Tensor, size: int, dim: int
) -> tuple[torch.Tensor, ...]:
    """Return one chunk when the dimension provably fits the split size."""
    if statically_known_true(tensor.size(dim) <= size):
        return (tensor,)
    return tensor.split(size, dim=dim)


def set_pinned_max_round_threshold(
    mb: int | None,
    force: bool = False,
) -> None:
    r"""Set the process-wide rounding threshold for pinned allocations.

    Args:
        mb: Threshold in MiB for power-of-two rounding of new pinned
            allocations. Requests above this threshold are not rounded up.
            ``None`` restores PyTorch's default threshold.
        force: Whether to replace an existing threshold.
    """
    if torch.__version__ < "2.14":
        return
    if mb is None:
        mb = (2**64 - 1) // 1024**2
    settings = torch._C._accelerator_getAllocatorSettings()
    if not force and "pinned_max_round_threshold_mb" in settings:
        return
    options = [
        option
        for option in settings.split(",")
        if option
        and option.split(":")[0].strip() != "pinned_max_round_threshold_mb"
    ]
    options.append(f"pinned_max_round_threshold_mb:{mb}")
    torch._C._accelerator_setAllocatorSettings(",".join(options))


def chunk_memory_limit(device: torch.device) -> int:
    r"""Bytes one chunk of a chunked operation may occupy on a CUDA device.

    The limit is the ``SDM_CHUNK_MEMORY_FRACTION`` (default ``0.05``) share of
    the device memory available to this process.
    """
    return int(
        torch.cuda.get_device_properties(device).total_memory
        * torch.cuda.get_per_process_memory_fraction(device)
        * float(os.getenv("SDM_CHUNK_MEMORY_FRACTION", "0.05"))
    )


# Chunks of this size copy between host and device at full bandwidth, while
# the three buffers of an `OffloadedTensor` stay small next to device memory.
_MAX_CHUNK_BYTES = 256 * 2**20


def rows_per_chunk(rows: int, row_bytes: int, device: torch.device) -> int:
    r"""Rows per chunk to process ``rows`` rows of ``row_bytes`` bytes each.

    Chunks hold at most 256 MiB and, on CUDA devices, at most
    :func:`chunk_memory_limit`, unless a single row exceeds the limit. The
    ``SDM_OFFLOAD_ROWS_PER_CHUNK`` environment variable overrides the limits.
    The result lies in ``[1, max(rows, 1)]``.
    """
    if "SDM_OFFLOAD_ROWS_PER_CHUNK" in os.environ:
        size = int(os.environ["SDM_OFFLOAD_ROWS_PER_CHUNK"])
    else:
        limit = _MAX_CHUNK_BYTES
        if device.type == "cuda":
            limit = min(limit, chunk_memory_limit(device))
        size = limit // max(row_bytes, 1)
    return max(min(size, rows), 1)


def resident_rows(
    rows: int,
    row_bytes: int,
    extra_bytes: int,
    device: torch.device,
) -> int:
    r"""Rows of ``row_bytes`` bytes each to keep on ``device`` out of ``rows``.

    On CUDA devices, the rows fit in the device memory available to this
    process, less ``extra_bytes`` that the caller allocates next to them and
    four times :func:`chunk_memory_limit` for the temporaries of the
    operations that run next to them, each bounded by one chunk. Elsewhere,
    device memory is host memory, so all rows stay on the device. The
    ``SDM_OFFLOAD_RESIDENT_ROWS`` environment variable overrides both. The
    result lies in ``[0, rows]``.
    """
    if "SDM_OFFLOAD_RESIDENT_ROWS" in os.environ:
        size = int(os.environ["SDM_OFFLOAD_RESIDENT_ROWS"])
    elif device.type == "cuda":
        free, total = torch.cuda.mem_get_info(device)
        limit = int(total * torch.cuda.get_per_process_memory_fraction(device))
        reserved = torch.cuda.memory_reserved(device)
        # Memory that the caching allocator reserves but does not use:
        unused = reserved - torch.cuda.memory_allocated(device)
        available = min(free, limit - reserved) + unused
        available -= extra_bytes + 4 * chunk_memory_limit(device)
        size = available // max(row_bytes, 1)
    else:
        size = rows
    return max(min(size, rows), 0)


def split_size(num_items: int, item_bytes: int, device: torch.device) -> int:
    r"""Split size of balanced chunks of items of ``item_bytes`` bytes each.

    On CUDA devices, chunks fit :func:`chunk_memory_limit`, unless a single
    item exceeds the limit. Autograd keeps the memory of every chunk, so one
    chunk holds all items elsewhere or while gradients are enabled. Compiled
    code also uses one chunk: a new number of chunks would force a recompile.
    """
    if (
        device.type != "cuda"
        or torch.is_grad_enabled()
        or torch.compiler.is_dynamo_compiling()
        or item_bytes == 0
    ):
        return max(num_items, 1)
    limit = max(chunk_memory_limit(device), 1)
    capacity = max(limit // item_bytes, 1)
    num_chunks = max(-(-num_items // capacity), 1)
    return max(-(-num_items // num_chunks), 1)
