# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from typing import cast

import pytest
import torch
from torch import Tensor

from sdm._offload import open_workspace
from sdm.cache import Cache, KVCacheDType, KVCacheEntry
from sdm.models.kumo.tabular.row_embedding import RowEmbedding
from sdm.testing import onlyCUDA, withCUDA
from sdm.testing.memory import LargestAllocation


def _randomize_residuals(encoder: RowEmbedding) -> RowEmbedding:
    # Residual branches are zero-initialized, so that every block would
    # leave its input unchanged.
    for parameter in encoder.parameters():
        if not parameter.any():
            torch.nn.init.normal_(parameter, std=0.1)
    return encoder


def _inputs(
    num_classes: int,
    device: torch.device,
) -> tuple[Tensor, Tensor, Tensor]:
    # Two leading dimensions, 6 context rows and 4 query rows with missing
    # values, including a column without observed context values:
    x = torch.randn(2, 3, 10, 4, device=device)
    x[0, 1, 7, 2] = torch.nan
    x[1, 0, [2, 8], 0] = torch.nan
    x[1, 2, :, 3] = torch.nan
    if num_classes > 0:
        y = torch.randint(num_classes, (2, 3, 6), device=device)
    else:
        y = torch.randn(2, 3, 6, device=device)
    # Categorical masks broadcast over leading dimensions:
    categorical_mask = torch.tensor([False, True, False, False], device=device)
    x = x.where(~categorical_mask[..., None, :], x.nan_to_num().round().abs())
    return x, y, categorical_mask


@withCUDA
def test_row_embedding(device: torch.device) -> None:
    encoder = RowEmbedding(
        num_classes=0,
        channels=16,
        num_layers=4,
        num_heads=2,
        group_size=3,
        num_frequencies=32,
        num_inducing_points=4,
        num_readout_tokens=2,
        device=device,
    )
    x = torch.randn(2, 5, 3, device=device)
    x[0, 0, 0] = torch.nan
    x[0, 4, 1] = torch.nan
    x[1, 1, 2] = torch.nan
    x[1, 3, 0] = torch.nan
    y = torch.randn(2, 3, device=device)
    categorical_mask = torch.zeros(2, 3, device=device, dtype=torch.bool)

    with torch.no_grad():
        expected = encoder(x, y, categorical_mask)
    assert expected.size() == (2, 5, 32)
    assert expected.device == device

    cache = Cache()
    with torch.no_grad():
        encoder(x[:, :3], y, categorical_mask, cache=cache)
        out = encoder(
            x[:, 3:],
            y[:, :0],
            categorical_mask,
            cache=cache.freeze(),
        )
    assert out.size() == (2, 2, 32)
    assert out.device == device
    torch.testing.assert_close(out, expected[:, 3:], atol=1e-5, rtol=1e-5)


@withCUDA
@pytest.mark.parametrize("rows_per_chunk", [1, 2, 5])
@pytest.mark.parametrize("num_classes", [0, 3])
def test_row_embedding_streamed_replay(
    device: torch.device,
    rows_per_chunk: int,
    num_classes: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SDM_OFFLOAD_ROWS_PER_CHUNK", str(rows_per_chunk))
    encoder = RowEmbedding(
        num_classes=num_classes,
        channels=16,
        num_layers=3,
        num_heads=2,
        group_size=3,
        num_frequencies=8,
        num_inducing_points=4,
        num_readout_tokens=2,
        device=device,
    )
    _randomize_residuals(encoder)
    x, y, categorical_mask = _inputs(num_classes, device)

    cache = Cache()
    with torch.no_grad():
        encoder(x[..., :6, :], y, categorical_mask, cache=cache)
        cache.freeze()
        for query in (x[..., 6:, :], x[..., 6:6, :]):
            expected = encoder(
                query, y[..., :0], categorical_mask, cache=cache
            )
            actual = encoder(
                query,
                y[..., :0],
                categorical_mask,
                cache=cache,
                offload=True,
            )
            assert actual.size() == expected.size()
            torch.testing.assert_close(actual, expected)


def test_row_embedding_streamed_replay_memory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SDM_OFFLOAD_ROWS_PER_CHUNK", "2")
    encoder = RowEmbedding(
        num_classes=0,
        channels=16,
        num_layers=2,
        num_heads=2,
        group_size=3,
        num_frequencies=8,
        num_inducing_points=4,
        num_readout_tokens=1,
    )
    x = torch.randn(2, 134, 12)
    y = torch.randn(2, 6)
    categorical_mask = torch.zeros(2, 12, dtype=torch.bool)

    cache = Cache()
    with torch.no_grad():
        encoder(x[:, :6], y, categorical_mask, cache=cache)
    cache.freeze()

    def largest_allocation(rows: int) -> tuple[int, int]:
        with torch.no_grad(), LargestAllocation() as allocation:
            out = encoder(
                x[:, 6 : 6 + rows],
                y[:, :0],
                categorical_mask,
                cache=cache,
                offload=True,
            )
        return allocation.nbytes, out.nbytes

    # Apart from the output, memory does not grow with the query rows:
    nbytes, _ = largest_allocation(rows=64)
    doubled_nbytes, out_nbytes = largest_allocation(rows=128)
    assert doubled_nbytes <= max(nbytes, out_nbytes)


@onlyCUDA
def test_row_embedding_streamed_replay_autocast(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SDM_OFFLOAD_ROWS_PER_CHUNK", "3")
    device = torch.device("cuda")
    encoder = RowEmbedding(
        num_classes=0,
        channels=64,
        num_layers=4,
        num_heads=4,
        group_size=3,
        num_frequencies=8,
        num_inducing_points=8,
        num_readout_tokens=2,
        device=device,
    )
    _randomize_residuals(encoder)
    x = torch.randn(3, 40, 7, device=device)
    y = torch.randn(3, 30, device=device)
    categorical_mask = torch.zeros(3, 7, device=device, dtype=torch.bool)

    cache = Cache()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        encoder(x[:, :30], y, categorical_mask, cache=cache)
        cache.freeze()
        expected = encoder(x[:, 30:], y[:, :0], categorical_mask, cache=cache)
        actual = encoder(
            x[:, 30:],
            y[:, :0],
            categorical_mask,
            cache=cache,
            offload=True,
        )
    assert actual.dtype == expected.dtype == torch.float16
    torch.testing.assert_close(actual, expected, atol=1e-2, rtol=1e-2)


@withCUDA
@pytest.mark.parametrize("rows_per_chunk", [1, 4, 6])
@pytest.mark.parametrize("resident_rows", [0, 3, 6])
@pytest.mark.parametrize("num_classes", [0, 3])
def test_row_embedding_offload(
    device: torch.device,
    rows_per_chunk: int,
    resident_rows: int,
    num_classes: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SDM_OFFLOAD_ROWS_PER_CHUNK", str(rows_per_chunk))
    monkeypatch.setenv("SDM_OFFLOAD_RESIDENT_ROWS", str(resident_rows))
    encoder = RowEmbedding(
        num_classes=num_classes,
        channels=16,
        num_layers=3,
        num_heads=2,
        group_size=3,
        num_frequencies=8,
        num_inducing_points=4,
        num_readout_tokens=2,
        device=device,
    )
    _randomize_residuals(encoder)
    x, y, categorical_mask = _inputs(num_classes, device)

    def assert_close(actual: object, expected: object) -> None:
        torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4)

    expected_cache, cache = Cache(), Cache()
    with torch.no_grad(), open_workspace(device):
        expected = encoder(
            x=x[..., :6, :],
            y=y,
            categorical_mask=categorical_mask,
            cache=expected_cache,
        )
        actual = encoder(
            x=x[..., :6, :],
            y=y,
            categorical_mask=categorical_mask,
            cache=cache,
            offload=True,
        )
        assert actual.size() == expected.size()
        assert_close(actual, expected)
        assert list(cache) == list(expected_cache)
        for key in expected_cache:
            assert_close(cache[key], expected_cache[key])

        # Replaying either cache predicts the same:
        expected_cache.freeze()
        cache.freeze()
        assert_close(
            actual=encoder(
                x=x[..., 6:, :],
                y=y[..., :0],
                categorical_mask=categorical_mask,
                cache=cache,
            ),
            expected=encoder(
                x=x[..., 6:, :],
                y=y[..., :0],
                categorical_mask=categorical_mask,
                cache=expected_cache,
            ),
        )

        # Context and query rows at once, also without context rows:
        for context in (y, y[..., :0]):
            assert_close(
                actual=encoder(x, context, categorical_mask, offload=True),
                expected=encoder(x, context, categorical_mask),
            )


@withCUDA
@pytest.mark.parametrize("name", ["fp8_per_head", "int8_key_fp8_value"])
def test_row_embedding_offload_kv_cache_dtype(
    device: torch.device,
    name: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SDM_OFFLOAD_ROWS_PER_CHUNK", "4")
    monkeypatch.setenv("SDM_OFFLOAD_RESIDENT_ROWS", "3")
    encoder = RowEmbedding(
        num_classes=3,
        channels=16,
        num_layers=3,
        num_heads=2,
        group_size=3,
        num_frequencies=8,
        num_inducing_points=4,
        num_readout_tokens=2,
        device=device,
    )
    _randomize_residuals(encoder)
    x, y, categorical_mask = _inputs(num_classes=3, device=device)
    kv_cache_dtype = KVCacheDType.from_registry(name)

    def fit_predict(offload: bool) -> tuple[Tensor, Cache]:
        cache = Cache(kv_cache_dtype={"row_embedding": kv_cache_dtype})
        with torch.no_grad():
            context = encoder(
                x=x[..., :6, :],
                y=y,
                categorical_mask=categorical_mask,
                cache=cache,
                offload=offload,
            )
            cache.freeze()
            query = encoder(
                x=x[..., 6:, :],
                y=y[..., :0],
                categorical_mask=categorical_mask,
                cache=cache,
            )
        return torch.cat([context, query], dim=-2), cache

    # Context and query rows attend to the stored keys and values. Rounding
    # to 8 bits can differ in a few elements, while attending to unquantized
    # keys and values would shift all outputs:
    actual, cache = fit_predict(offload=True)
    expected, expected_cache = fit_predict(offload=False)
    assert (actual - expected).abs().mean() < 1e-4

    # Keys, values and scales are stored in the memory layout of the default
    # path, up to the strides of dimensions of size 1:
    for i in range(3):
        key = f"row_embedding.col_block{i}"
        layout, expected_layout = (
            [
                (tensor.size(), tensor.squeeze().stride())
                for tensor in cast(KVCacheEntry, c[key])._tensors()
            ]
            for c in (cache, expected_cache)
        )
        assert layout == expected_layout


def test_row_embedding_offload_memory(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SDM_OFFLOAD_ROWS_PER_CHUNK", "2")
    monkeypatch.setenv("SDM_OFFLOAD_RESIDENT_ROWS", "0")
    encoder = RowEmbedding(
        num_classes=0,
        channels=16,
        num_layers=2,
        num_heads=2,
        group_size=3,
        num_frequencies=8,
        num_inducing_points=4,
        num_readout_tokens=1,
    )
    x = torch.randn(2, 128, 12)
    y = torch.randn(2, 128)
    categorical_mask = torch.zeros(12, dtype=torch.bool)

    def largest_allocation(rows: int) -> tuple[int, int]:
        device = torch.device("cpu")
        with torch.no_grad(), open_workspace(device) as workspace:
            # On CPU, host memory is device memory too. Allocate ample host
            # memory beforehand to measure the device memory alone:
            workspace.borrow(numel=2**20, dtype=torch.float32)
            workspace.release()
            with LargestAllocation() as allocation:
                out = encoder(
                    x=x[:, :rows],
                    y=y[:, :rows],
                    categorical_mask=categorical_mask,
                    offload=True,
                )
        return allocation.nbytes, out.nbytes

    # Apart from the output, memory does not grow with the context rows:
    nbytes, _ = largest_allocation(rows=64)
    doubled_nbytes, out_nbytes = largest_allocation(rows=128)
    assert doubled_nbytes <= max(nbytes, out_nbytes)


@onlyCUDA
def test_row_embedding_offload_peak_memory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("SDM_OFFLOAD_ROWS_PER_CHUNK", raising=False)
    device = torch.device("cuda", torch.cuda.current_device())
    encoder = RowEmbedding(
        num_classes=0,
        channels=64,
        num_layers=2,
        num_heads=2,
        group_size=3,
        num_frequencies=8,
        num_inducing_points=8,
        num_readout_tokens=1,
        device=device,
    )
    _randomize_residuals(encoder)
    x = torch.randn(2**19, 127, device=device)
    y = torch.randn(2**19, device=device)
    categorical_mask = torch.zeros(127, device=device, dtype=torch.bool)
    # The float16 tokens of the default path take 8 GiB:
    tokens_nbytes = 2**19 * (1 + 127) * 64 * 2

    def run(offload: bool) -> tuple[Tensor, int]:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        before = torch.cuda.memory_allocated(device)
        with (
            torch.no_grad(),
            torch.autocast("cuda", dtype=torch.float16),
            open_workspace(device),
        ):
            out = encoder(
                x=x,
                y=y,
                categorical_mask=categorical_mask,
                cache=Cache(),
                offload=offload,
            )
        torch.cuda.synchronize(device)
        return out, torch.cuda.max_memory_allocated(device) - before

    # With all rows in host memory, the chunks and temporaries of offloading
    # take a fraction of the tokens:
    monkeypatch.setenv("SDM_OFFLOAD_RESIDENT_ROWS", "0")
    run(offload=False)
    run(offload=True)
    _, nbytes = run(offload=True)
    assert nbytes < tokens_nbytes // 2

    # Below the peak memory of the default path, offloading keeps as many
    # rows on the device as fit:
    monkeypatch.delenv("SDM_OFFLOAD_RESIDENT_ROWS")
    expected, default_nbytes = run(offload=False)
    torch.cuda.empty_cache()
    fraction = torch.cuda.get_per_process_memory_fraction(device)
    total = torch.cuda.get_device_properties(device).total_memory
    limit = torch.cuda.memory_allocated(device) + 0.6 * default_nbytes
    try:
        torch.cuda.set_per_process_memory_fraction(limit / total, device)
        actual, _ = run(offload=True)
    finally:
        torch.cuda.set_per_process_memory_fraction(fraction, device)
        torch.cuda.empty_cache()
    torch.testing.assert_close(actual, expected, atol=1e-2, rtol=1e-2)


@withCUDA
@pytest.mark.parametrize("resident_rows", [0, 10, 30])
def test_row_embedding_offload_autocast(
    device: torch.device,
    resident_rows: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SDM_OFFLOAD_ROWS_PER_CHUNK", "4")
    monkeypatch.setenv("SDM_OFFLOAD_RESIDENT_ROWS", str(resident_rows))
    # CPU autocast runs in bfloat16, which has fewer mantissa bits:
    dtype, tol = (
        (torch.float16, 1e-2)
        if device.type == "cuda"
        else (torch.bfloat16, 1e-1)
    )
    encoder = RowEmbedding(
        num_classes=0,
        channels=64,
        num_layers=4,
        num_heads=4,
        group_size=3,
        num_frequencies=8,
        num_inducing_points=8,
        num_readout_tokens=2,
        device=device,
    )
    _randomize_residuals(encoder)
    x = torch.randn(3, 40, 7, device=device)
    y = torch.randn(3, 30, device=device)
    categorical_mask = torch.zeros(3, 7, device=device, dtype=torch.bool)

    def assert_close(actual: object, expected: object) -> None:
        torch.testing.assert_close(actual, expected, atol=tol, rtol=tol)

    expected_cache, cache = Cache(), Cache()
    with (
        torch.no_grad(),
        torch.autocast(device.type, dtype=dtype),
        open_workspace(device),
    ):
        expected = encoder(
            x=x[:, :30],
            y=y,
            categorical_mask=categorical_mask,
            cache=expected_cache,
        )
        actual = encoder(
            x=x[:, :30],
            y=y,
            categorical_mask=categorical_mask,
            cache=cache,
            offload=True,
        )
        assert actual.dtype == expected.dtype == dtype
        assert_close(actual, expected)
        # Recorded keys and values also match in dtype:
        assert list(cache) == list(expected_cache)
        for key in expected_cache:
            assert_close(cache[key], expected_cache[key])
        assert_close(
            actual=encoder(x, y, categorical_mask, offload=True),
            expected=encoder(x, y, categorical_mask),
        )
