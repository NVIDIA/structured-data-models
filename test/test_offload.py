# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import gc

import pytest
import torch
from torch import Tensor

from sdm._offload import (
    HostWorkspace,
    OffloadedTensor,
    active_workspace,
    open_workspace,
)
from sdm.testing import onlyCUDA, withCUDA


def _random(shape: tuple[int, ...], dtype: torch.dtype) -> Tensor:
    if dtype == torch.bool:
        return torch.rand(shape) < 0.5
    return (100 * torch.randn(shape)).to(dtype)


def _write(offloaded: OffloadedTensor, values: Tensor) -> None:
    for rows, chunk in offloaded.chunks(load=False):
        chunk.copy_(values[rows])


def _add(offloaded: OffloadedTensor, value: float) -> None:
    for _, chunk in offloaded.chunks():
        chunk.add_(value)


def _read(offloaded: OffloadedTensor, like: Tensor) -> Tensor:
    out = torch.empty_like(like)
    for rows, chunk in offloaded.chunks(store=False):
        out[rows] = chunk
    return out


@withCUDA
@pytest.mark.parametrize(
    ("rows", "rows_per_chunk", "resident_rows", "row_shape", "dtype"),
    [
        (12, 4, 0, (), torch.float32),
        (10, 3, 0, (3,), torch.int64),
        (2, 5, 0, (2, 5), torch.bfloat16),
        (0, 4, 0, (4,), torch.bool),
        (100, 1, 0, (2, 5), torch.bfloat16),
        (10, 3, 4, (), torch.float32),
        (10, 3, 10, (3,), torch.int64),
        (10, 3, 20, (4,), torch.bool),
    ],
)
def test_offloaded_tensor_round_trip(
    device: torch.device,
    rows: int,
    rows_per_chunk: int,
    resident_rows: int,
    row_shape: tuple[int, ...],
    dtype: torch.dtype,
) -> None:
    values = _random((rows, *row_shape), dtype).to(device)

    with OffloadedTensor(
        rows=rows,
        row_shape=row_shape,
        dtype=dtype,
        device=device,
        rows_per_chunk=rows_per_chunk,
        resident_rows=resident_rows,
    ) as offloaded:
        _write(offloaded, values)
        assert torch.equal(_read(offloaded, values), values)
        assert torch.equal(_read(offloaded, values), values)


@withCUDA
def test_offloaded_tensor_chunks(device: torch.device) -> None:
    with OffloadedTensor(
        rows=11,
        row_shape=(2,),
        dtype=torch.float32,
        device=device,
        rows_per_chunk=3,
        resident_rows=4,
    ) as offloaded:
        chunks = list(offloaded.chunks(load=False, store=False))

    assert [(rows.start, rows.stop) for rows, _ in chunks] == [
        (0, 3),
        (3, 4),
        (4, 7),
        (7, 10),
        (10, 11),
    ]
    for rows, chunk in chunks:
        assert chunk.shape == (rows.stop - rows.start, 2)
        assert chunk.device == device


@withCUDA
def test_offloaded_tensor_load_and_store(device: torch.device) -> None:
    values = torch.randn(10, 2, device=device)

    with OffloadedTensor(
        rows=10,
        row_shape=(2,),
        dtype=torch.float32,
        device=device,
        rows_per_chunk=3,
        resident_rows=3,
    ) as offloaded:
        _write(offloaded, values)
        _add(offloaded, 1)
        assert torch.equal(_read(offloaded, values), values + 1)

        # Writes to resident chunks persist without storing:
        for _, chunk in offloaded.chunks(store=False):
            chunk.add_(1)
        expected = values + 1
        expected[:3] += 1
        assert torch.equal(_read(offloaded, values), expected)


@withCUDA
def test_offloaded_tensor_early_exit(device: torch.device) -> None:
    values = torch.randn(30, 4, device=device)

    with OffloadedTensor(
        rows=30,
        row_shape=(4,),
        dtype=torch.float32,
        device=device,
        rows_per_chunk=2,
    ) as offloaded:
        _write(offloaded, values)
        for rows, chunk in offloaded.chunks():
            if device.type == "cuda":  # Let copies run ahead of compute.
                torch.cuda._sleep(1_000_000)
            chunk.add_(1)
            if rows.stop == 10:
                break

        # The pass stored the chunks before the last one:
        expected = values.clone()
        expected[:8] += 1
        assert torch.equal(_read(offloaded, values), expected)


def _fill_and_fail(offloaded: OffloadedTensor) -> None:
    with offloaded:
        for _, chunk in offloaded.chunks():
            chunk.fill_(1)
            raise ValueError("stop")


@withCUDA
def test_offloaded_tensor_close(device: torch.device) -> None:
    with HostWorkspace(device) as workspace:
        offloaded = OffloadedTensor(
            rows=10,
            row_shape=(2,),
            dtype=torch.float32,
            device=device,
            rows_per_chunk=3,
            workspace=workspace,
        )
        with pytest.raises(ValueError, match="stop"):
            _fill_and_fail(offloaded)

        workspace.borrow(1, torch.float32)  # The tensor returned its memory.
        workspace.release()
        offloaded.close()

        with pytest.raises(RuntimeError, match="closed"):
            next(offloaded.chunks())

        with OffloadedTensor(
            rows=10,
            row_shape=(2,),
            dtype=torch.float32,
            device=device,
            rows_per_chunk=3,
            workspace=workspace,
        ) as offloaded:
            chunks = offloaded.chunks()
            next(chunks)
        with pytest.raises(RuntimeError, match="closed"):
            next(chunks)


@withCUDA
def test_host_workspace(device: torch.device) -> None:
    with HostWorkspace(device) as workspace:
        buffer = workspace.borrow(4, torch.float32)
        assert buffer.shape == (4,)
        assert buffer.dtype == torch.float32
        assert buffer.device == torch.device("cpu")
        assert buffer.is_pinned() == (device.type == "cuda")
        with pytest.raises(AssertionError):
            workspace.borrow(1, torch.float32)
        workspace.release()

        # Requests share one buffer that grows to the largest request:
        assert workspace.borrow(8, torch.float16).data_ptr() == (
            buffer.data_ptr()
        )
        workspace.release()
        buffer = workspace.borrow(16, torch.float32)
        workspace.release()
        assert workspace.borrow(2, torch.int64).data_ptr() == (
            buffer.data_ptr()
        )
        workspace.release()

    if device.type == "cuda":
        # Growing the buffer unpins the smaller buffer:
        torch.accelerator.empty_host_cache()
        baseline = torch.cuda.host_memory_stats()["allocated_bytes.current"]
        with HostWorkspace(device) as workspace:
            workspace.borrow(2**18, torch.float32)
            workspace.release()
            buffer = workspace.borrow(2**20, torch.float32)
            workspace.release()
            stats = torch.cuda.host_memory_stats()
            assert stats["allocated_bytes.current"] - baseline == buffer.nbytes

        # A workspace that lent no memory keeps the cached pinned memory:
        torch.empty(2**20, dtype=torch.uint8, pin_memory=True)
        cached = torch.cuda.host_memory_stats()["allocated_bytes.current"]
        HostWorkspace(device).close()
        stats = torch.cuda.host_memory_stats()
        assert stats["allocated_bytes.current"] == cached


def _fail_in_workspace(device: torch.device, outer: HostWorkspace) -> None:
    with open_workspace(device) as inner:
        assert inner is not outer
        assert active_workspace() is inner
        raise ValueError("stop")


@withCUDA
def test_open_workspace(device: torch.device) -> None:
    assert active_workspace() is None
    with open_workspace(device) as outer:
        assert active_workspace() is outer
        assert outer.borrow(4, torch.float32).is_pinned() == (
            device.type == "cuda"
        )
        outer.release()
        with pytest.raises(ValueError, match="stop"):
            _fail_in_workspace(device, outer)
        assert active_workspace() is outer
    assert active_workspace() is None


@withCUDA
def test_offloaded_tensor_workspace(device: torch.device) -> None:
    small = torch.randn(6, 2, device=device)
    large = torch.randn(9, 4, device=device, dtype=torch.float64)

    with HostWorkspace(device) as workspace:
        for values in [small, large, small]:
            with OffloadedTensor(
                rows=values.size(0),
                row_shape=tuple(values.shape[1:]),
                dtype=values.dtype,
                device=device,
                rows_per_chunk=2,
                workspace=workspace,
            ) as offloaded:
                with pytest.raises(AssertionError):
                    workspace.borrow(1, torch.uint8)
                _write(offloaded, values)
                assert torch.equal(_read(offloaded, values), values)


@onlyCUDA
def test_offloaded_tensor_delayed_compute() -> None:
    device = torch.device("cuda")
    values = torch.randint(-100, 100, (50, 8), device=device).float()
    out = torch.empty_like(values)

    with OffloadedTensor(
        rows=50,
        row_shape=(8,),
        dtype=torch.float32,
        device=device,
        rows_per_chunk=2,
    ) as offloaded:
        sync_debug_mode = torch.cuda.get_sync_debug_mode()
        torch.cuda.set_sync_debug_mode("error")
        try:
            for rows, chunk in offloaded.chunks(load=False):
                torch.cuda._sleep(1_000_000)
                chunk.copy_(values[rows])
            for _ in range(3):
                for _, chunk in offloaded.chunks():
                    torch.cuda._sleep(1_000_000)
                    chunk.add_(1)
            for rows, chunk in offloaded.chunks(store=False):
                torch.cuda._sleep(1_000_000)
                out[rows] = 2 * chunk
                chunk.zero_()
        finally:
            torch.cuda.set_sync_debug_mode(sync_debug_mode)

    assert torch.equal(out, 2 * (values + 3))


@onlyCUDA
def test_offloaded_tensor_device_memory() -> None:
    device = torch.device("cuda")

    def peak_memory(rows: int) -> int:
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        baseline = torch.cuda.memory_allocated()
        with OffloadedTensor(
            rows=rows,
            row_shape=(16,),
            dtype=torch.float32,
            device=device,
            rows_per_chunk=4,
        ) as offloaded:
            _add(offloaded, 1)
            _add(offloaded, 1)
        assert torch.cuda.memory_allocated() == baseline
        return torch.cuda.max_memory_allocated() - baseline

    assert peak_memory(12) == peak_memory(1200)
