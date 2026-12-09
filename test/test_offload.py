# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import gc

import pytest
import torch
from torch import Tensor

from sdm.offload import HostWorkspace, OffloadedTensor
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
    ("rows", "rows_per_chunk", "row_shape", "dtype"),
    [
        (12, 4, (), torch.float32),
        (10, 3, (3,), torch.int64),
        (2, 5, (2, 5), torch.bfloat16),
        (0, 4, (4,), torch.bool),
        (100, 1, (2, 5), torch.bfloat16),
        (10, None, (3,), torch.float16),
    ],
)
def test_offloaded_tensor_round_trip(
    device: torch.device,
    rows: int,
    rows_per_chunk: int | None,
    row_shape: tuple[int, ...],
    dtype: torch.dtype,
) -> None:
    values = _random((rows, *row_shape), dtype).to(device)

    with (
        HostWorkspace(device) as workspace,
        OffloadedTensor(
            rows=rows,
            row_shape=row_shape,
            dtype=dtype,
            device=device,
            workspace=workspace,
            rows_per_chunk=rows_per_chunk,
        ) as offloaded,
    ):
        _write(offloaded, values)
        assert torch.equal(_read(offloaded, values), values)
        _add(offloaded, 1)
        assert torch.equal(_read(offloaded, values), values + 1)


@withCUDA
def test_offloaded_tensor_chunks(device: torch.device) -> None:
    with (
        HostWorkspace(device) as workspace,
        OffloadedTensor(
            rows=10,
            row_shape=(2,),
            dtype=torch.float32,
            device=device,
            workspace=workspace,
            rows_per_chunk=3,
        ) as offloaded,
    ):
        chunks = list(offloaded.chunks(load=False, store=False))

    assert [(rows.start, rows.stop) for rows, _ in chunks] == [
        (0, 3),
        (3, 6),
        (6, 9),
        (9, 10),
    ]
    for rows, chunk in chunks:
        assert chunk.shape == (rows.stop - rows.start, 2)
        assert chunk.device == device


@withCUDA
def test_offloaded_tensor_discards_without_store(device: torch.device) -> None:
    values = torch.randn(10, 2, device=device)

    with (
        HostWorkspace(device) as workspace,
        OffloadedTensor(
            rows=10,
            row_shape=(2,),
            dtype=torch.float32,
            device=device,
            workspace=workspace,
            rows_per_chunk=3,
        ) as offloaded,
    ):
        _write(offloaded, values)
        for _, chunk in offloaded.chunks(store=False):
            chunk.add_(1)
        assert torch.equal(_read(offloaded, values), values)


@withCUDA
def test_offloaded_tensor_early_exit(device: torch.device) -> None:
    values = torch.randn(30, 4, device=device)

    with (
        HostWorkspace(device) as workspace,
        OffloadedTensor(
            rows=30,
            row_shape=(4,),
            dtype=torch.float32,
            device=device,
            workspace=workspace,
            rows_per_chunk=2,
        ) as offloaded,
    ):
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
    def offloaded_tensor(workspace: HostWorkspace) -> OffloadedTensor:
        return OffloadedTensor(
            rows=10,
            row_shape=(2,),
            dtype=torch.float32,
            device=device,
            workspace=workspace,
            rows_per_chunk=3,
        )

    with HostWorkspace(device) as workspace:
        offloaded = offloaded_tensor(workspace)
        # The workspace lends its memory to one tensor at a time:
        with pytest.raises(RuntimeError, match="one offloaded tensor"):
            offloaded_tensor(workspace)
        with pytest.raises(ValueError, match="stop"):
            _fill_and_fail(offloaded)
        with pytest.raises(RuntimeError, match="closed"):
            next(offloaded.chunks())

        # Closing returned the memory:
        with offloaded_tensor(workspace) as offloaded:
            chunks = offloaded.chunks()
            next(chunks)
        with pytest.raises(RuntimeError, match="closed"):
            next(chunks)


@withCUDA
def test_host_workspace(device: torch.device) -> None:
    small = torch.randn(6, 2, device=device)
    large = torch.randn(9, 4, device=device, dtype=torch.float64)

    with HostWorkspace(device) as workspace:
        for values in [small, large, small]:
            with OffloadedTensor(
                rows=values.size(0),
                row_shape=tuple(values.shape[1:]),
                dtype=values.dtype,
                device=device,
                workspace=workspace,
                rows_per_chunk=2,
            ) as offloaded:
                _write(offloaded, values)
                assert torch.equal(_read(offloaded, values), values)


@onlyCUDA
def test_host_workspace_pinned_memory() -> None:
    device = torch.device("cuda", torch.cuda.current_device())

    def allocated() -> int:
        return torch.cuda.host_memory_stats()["allocated_bytes.current"]

    def write(workspace: HostWorkspace, rows: int) -> None:
        with OffloadedTensor(
            rows=rows,
            row_shape=(2**10,),
            dtype=torch.float32,
            device=device,
            workspace=workspace,
        ) as offloaded:
            _write(offloaded, torch.zeros(rows, 2**10, device=device))

    gc.collect()
    torch.accelerator.empty_host_cache()
    baseline = allocated()
    with HostWorkspace(device) as workspace:
        # Tensors share one pinned buffer, which grows to the largest one:
        for rows, nbytes in ((256, 2**20), (1024, 2**22), (256, 2**22)):
            write(workspace, rows)
            assert allocated() - baseline == nbytes
    assert allocated() == baseline


@onlyCUDA
def test_offloaded_tensor_delayed_compute() -> None:
    device = torch.device("cuda", torch.cuda.current_device())
    values = torch.randint(-100, 100, (50, 8), device=device).float()
    out = torch.empty_like(values)

    with (
        HostWorkspace(device) as workspace,
        OffloadedTensor(
            rows=50,
            row_shape=(8,),
            dtype=torch.float32,
            device=device,
            workspace=workspace,
            rows_per_chunk=2,
        ) as offloaded,
    ):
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
    device = torch.device("cuda", torch.cuda.current_device())

    def peak_memory(rows: int) -> int:
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        baseline = torch.cuda.memory_allocated()
        with (
            HostWorkspace(device) as workspace,
            OffloadedTensor(
                rows=rows,
                row_shape=(16,),
                dtype=torch.float32,
                device=device,
                workspace=workspace,
                rows_per_chunk=4,
            ) as offloaded,
        ):
            _add(offloaded, 1)
            _add(offloaded, 1)
        assert torch.cuda.memory_allocated() == baseline
        return torch.cuda.max_memory_allocated() - baseline

    assert peak_memory(12) == peak_memory(1200)


@onlyCUDA
def test_host_workspace_out_of_memory() -> None:
    device = torch.device("cuda", torch.cuda.current_device())

    with (
        HostWorkspace(device) as workspace,
        pytest.raises(RuntimeError) as info,
    ):
        OffloadedTensor(
            rows=2**40,
            row_shape=(4,),
            dtype=torch.float32,
            device=device,
            workspace=workspace,
            rows_per_chunk=1,
        )
    assert "Offloading needs 16384.0 GiB of free host memory." in (
        info.value.__notes__
    )
