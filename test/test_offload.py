# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import gc
import itertools
from typing import cast

import pytest
import torch
from torch import Tensor

from sdm.cache import KVCacheEntry
from sdm.nn import InducedTransformerBlock, RMSNorm, TransformerBlock
from sdm.offload import HostWorkspace, Site, Step, _OffloadedTensor, run_passes
from sdm.testing import onlyCUDA, withCUDA


def _random(shape: tuple[int, ...], dtype: torch.dtype) -> Tensor:
    if dtype == torch.bool:
        return torch.rand(shape) < 0.5
    return (100 * torch.randn(shape)).to(dtype)


def _write(offloaded: _OffloadedTensor, values: Tensor) -> None:
    for rows, chunk in offloaded.chunks(load=False):
        chunk.copy_(values[rows])


def _add(offloaded: _OffloadedTensor, value: float) -> None:
    for _, chunk in offloaded.chunks():
        chunk.add_(value)


def _read(offloaded: _OffloadedTensor, like: Tensor) -> Tensor:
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
        _OffloadedTensor(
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
        _OffloadedTensor(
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
        _OffloadedTensor(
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
        _OffloadedTensor(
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


def _fill_and_fail(offloaded: _OffloadedTensor) -> None:
    with offloaded:
        for _, chunk in offloaded.chunks():
            chunk.fill_(1)
            raise ValueError("stop")


@withCUDA
def test_offloaded_tensor_close(device: torch.device) -> None:
    def offloaded_tensor(workspace: HostWorkspace) -> _OffloadedTensor:
        return _OffloadedTensor(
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
        with pytest.raises(RuntimeError, match="one token table"):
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
            with _OffloadedTensor(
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
        with _OffloadedTensor(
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
        _OffloadedTensor(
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
            _OffloadedTensor(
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


def _induced_block(device: torch.device) -> InducedTransformerBlock:
    def transformer_block() -> TransformerBlock:
        return TransformerBlock(
            channels=16,
            num_query_heads=2,
            mlp=torch.nn.Linear(16, 16, device=device),
            query_norm=RMSNorm(16, device=device),
            key_value_norm=RMSNorm(16, device=device),
            device=device,
        )

    module = InducedTransformerBlock(
        channels=16,
        num_inducing_points=3,
        inducing_block=transformer_block(),
        output_block=transformer_block(),
        device=device,
    )
    # Randomize zero-initialized output projections so attention contributes.
    for param in module.parameters():
        torch.nn.init.normal_(param, std=0.5)
    return module


def _dense(
    program: list[Step | Site],
    batch_shape: tuple[int, ...],
    rows: int,
    context_rows: int,
    row_shape: tuple[int, ...],
    device: torch.device,
) -> list[KVCacheEntry]:  # [*B, *lead, T, M, H, D // H] per site
    # Runs the program on all rows at once, with the keys and values of each
    # site over the context rows.
    entries: list[list[KVCacheEntry]] = []
    for index in itertools.product(*map(range, batch_shape)):
        entries.append([])
        tokens = torch.empty(rows, *row_shape, device=device)
        for item in program:
            if not isinstance(item, tuple):
                item(index, slice(0, rows), tokens)
                continue
            block, token_slice = cast(Site, item)
            keys = tokens[..., token_slice, :].movedim(0, -2)  # [..., R, D]
            context = keys[..., :context_rows, :]
            _, entry = block(
                query=context[..., :0, :],
                key_value=context,
                return_key_value=True,
            )
            keys.copy_(block(query=keys, key_value=context))
            entries[-1].append(entry)
    return [
        KVCacheEntry(
            key=torch.stack([e.key for e in site]).view(
                *batch_shape, *site[0].key.size()
            ),
            value=torch.stack([e.value for e in site]).view(
                *batch_shape, *site[0].value.size()
            ),
        )
        for site in zip(*entries, strict=True)
    ]


@withCUDA
@pytest.mark.parametrize("rows_per_chunk", [1, 3, None])
@pytest.mark.parametrize(
    ("batch_shape", "row_shape"), [((2,), (4, 16)), ((), (2, 4, 16))]
)
@pytest.mark.parametrize("query_rows", [0, 5])
@torch.no_grad()
def test_run_passes(
    device: torch.device,
    rows_per_chunk: int | None,
    batch_shape: tuple[int, ...],
    row_shape: tuple[int, ...],
    query_rows: int,
) -> None:
    context_rows = 7
    rows = context_rows + query_rows
    x = torch.randn(*batch_shape, rows, *row_shape, device=device)
    # Labels of the context rows:
    labels = torch.randn_like(x)
    labels.narrow(len(batch_shape), context_rows, query_rows).zero_()
    blocks = [_induced_block(device) for _ in range(3)]
    mlp = torch.nn.Linear(16, 16, device=device)
    out = x.new_empty(*batch_shape, rows, *row_shape[:-2], 1, 16)

    def embed(index: tuple[int, ...], rows: slice, tokens: Tensor) -> None:
        torch.add(x[index][rows], labels[index][rows], out=tokens)

    def update(index: tuple[int, ...], rows: slice, tokens: Tensor) -> None:
        tokens += mlp(tokens)

    def readout(index: tuple[int, ...], rows: slice, tokens: Tensor) -> None:
        out[index][rows] = tokens[..., :1, :]

    # Sites on the cells after the first token, two of them back to back:
    program: list[Step | Site] = [
        embed,
        (blocks[0], slice(1, None)),
        update,
        (blocks[1], slice(1, None)),
        (blocks[2], slice(1, None)),
        update,
        readout,
    ]
    expected_entries = _dense(
        program,
        batch_shape=batch_shape,
        rows=rows,
        context_rows=context_rows,
        row_shape=row_shape,
        device=device,
    )
    expected = out.clone()

    with HostWorkspace(device) as workspace:
        entries = run_passes(
            program=program,
            batch_shape=batch_shape,
            rows=rows,
            context_rows=context_rows,
            row_shape=row_shape,
            dtype=torch.float32,
            device=device,
            workspace=workspace,
            return_key_value=True,
            rows_per_chunk=rows_per_chunk,
        )
        assert entries is not None
        torch.testing.assert_close(
            actual=out, expected=expected, rtol=1e-4, atol=1e-4
        )
        for entry, expected_entry in zip(
            entries, expected_entries, strict=True
        ):
            torch.testing.assert_close(
                actual=(entry.key, entry.value),
                expected=(expected_entry.key, expected_entry.value),
                rtol=1e-4,
                atol=1e-4,
            )

        out.zero_()
        assert (
            run_passes(
                program=program,
                batch_shape=batch_shape,
                rows=rows,
                context_rows=context_rows,
                row_shape=row_shape,
                dtype=torch.float32,
                device=device,
                workspace=workspace,
                rows_per_chunk=rows_per_chunk,
            )
            is None
        )
        torch.testing.assert_close(
            actual=out, expected=expected, rtol=1e-4, atol=1e-4
        )


def test_run_passes_without_embedding() -> None:
    device = torch.device("cpu")
    program: list[Step | Site] = [(_induced_block(device), slice(None))]
    with (
        HostWorkspace(device) as workspace,
        pytest.raises(ValueError, match="start with a step"),
    ):
        run_passes(
            program=program,
            batch_shape=(),
            rows=4,
            context_rows=4,
            row_shape=(2, 16),
            dtype=torch.float32,
            device=device,
            workspace=workspace,
        )


@onlyCUDA
def test_host_workspace_out_of_memory() -> None:
    device = torch.device("cuda", torch.cuda.current_device())

    with (
        HostWorkspace(device) as workspace,
        pytest.raises(RuntimeError) as info,
    ):
        _OffloadedTensor(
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
