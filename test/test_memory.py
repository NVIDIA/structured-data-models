# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from sdm._memory import chunk_memory_limit, resident_rows, rows_per_chunk
from sdm.testing import onlyCUDA


def test_rows_per_chunk(monkeypatch: pytest.MonkeyPatch) -> None:
    device = torch.device("cpu")
    monkeypatch.delenv("SDM_OFFLOAD_ROWS_PER_CHUNK", raising=False)
    assert rows_per_chunk(rows=10, row_bytes=4, device=device) == 10
    assert rows_per_chunk(rows=0, row_bytes=4, device=device) == 1
    # Chunks hold at most 256 MiB, or a single larger row:
    assert rows_per_chunk(rows=10, row_bytes=2**27, device=device) == 2
    assert rows_per_chunk(rows=10, row_bytes=2**30, device=device) == 1

    monkeypatch.setenv("SDM_OFFLOAD_ROWS_PER_CHUNK", "3")
    assert rows_per_chunk(rows=10, row_bytes=4, device=device) == 3
    assert rows_per_chunk(rows=2, row_bytes=4, device=device) == 2


@onlyCUDA
def test_rows_per_chunk_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    device = torch.device("cuda", torch.cuda.current_device())
    monkeypatch.delenv("SDM_OFFLOAD_ROWS_PER_CHUNK", raising=False)
    limit = min(chunk_memory_limit(device), 256 * 2**20)
    rows = rows_per_chunk(rows=2**40, row_bytes=1000, device=device)
    assert rows * 1000 <= limit
    # A row beyond the limit forms a chunk of its own:
    assert rows_per_chunk(rows=5, row_bytes=2 * limit, device=device) == 1


def test_resident_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    device = torch.device("cpu")
    monkeypatch.delenv("SDM_OFFLOAD_RESIDENT_ROWS", raising=False)
    # Device memory is host memory:
    assert (
        resident_rows(rows=10, row_bytes=4, extra_bytes=0, device=device) == 10
    )

    monkeypatch.setenv("SDM_OFFLOAD_RESIDENT_ROWS", "3")
    assert (
        resident_rows(rows=10, row_bytes=4, extra_bytes=0, device=device) == 3
    )
    assert (
        resident_rows(rows=2, row_bytes=4, extra_bytes=0, device=device) == 2
    )


@onlyCUDA
def test_resident_rows_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    device = torch.device("cuda", torch.cuda.current_device())
    monkeypatch.delenv("SDM_OFFLOAD_RESIDENT_ROWS", raising=False)
    free, _ = torch.cuda.mem_get_info(device)
    unused = torch.cuda.memory_reserved(device)
    unused -= torch.cuda.memory_allocated(device)
    rows = resident_rows(
        rows=2**40,
        row_bytes=1000,
        extra_bytes=0,
        device=device,
    )
    assert 0 < rows * 1000 <= free + unused
    # Fewer rows fit next to other allocations:
    assert (
        resident_rows(
            rows=2**40,
            row_bytes=1000,
            extra_bytes=1000 * (rows // 2),
            device=device,
        )
        <= rows - rows // 2
    )
    assert (
        resident_rows(rows=5, row_bytes=1000, extra_bytes=0, device=device)
        == 5
    )
    assert (
        resident_rows(rows=5, row_bytes=2**60, extra_bytes=0, device=device)
        == 0
    )
