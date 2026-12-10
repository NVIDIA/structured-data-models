# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from typing import cast

import pytest
import torch
from torch import Tensor

from sdm.cache import Cache, KVCacheEntry, KVCacheFormat
from sdm.models.kumo.tabular.row_embedding import RowEmbedding
from sdm.nn.attention_backend import TorchAttentionBackend
from sdm.offload import HostWorkspace
from sdm.testing import onlyCUDA, withCUDA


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
@pytest.mark.parametrize("rows_per_chunk", [1, 4, 6])
@pytest.mark.parametrize("num_classes", [0, 3])
def test_row_embedding_offload(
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

    def assert_close(actual: object, expected: object) -> None:
        torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4)

    expected_cache, cache = Cache(), Cache()
    with torch.no_grad(), HostWorkspace(device) as workspace:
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
            offload=workspace,
        )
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

        # Context and query rows at once:
        assert_close(
            actual=encoder(x, y, categorical_mask, offload=workspace),
            expected=encoder(x, y, categorical_mask),
        )


@withCUDA
@pytest.mark.parametrize("name", ["fp8_per_head", "int8_key_fp8_value"])
def test_row_embedding_offload_kv_cache_format(
    device: torch.device,
    name: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SDM_OFFLOAD_ROWS_PER_CHUNK", "4")
    backend = TorchAttentionBackend()
    backend.kv_cache_format = KVCacheFormat.from_registry(name)
    encoder = RowEmbedding(
        num_classes=3,
        channels=16,
        num_layers=3,
        num_heads=2,
        group_size=3,
        num_frequencies=8,
        num_inducing_points=4,
        num_readout_tokens=2,
        attention_backend=backend,
        device=device,
    )
    _randomize_residuals(encoder)
    x, y, categorical_mask = _inputs(num_classes=3, device=device)

    def fit_predict(offload: bool) -> tuple[Tensor, Cache]:
        cache = Cache()
        with torch.no_grad(), HostWorkspace(device) as workspace:
            context = encoder(
                x=x[..., :6, :],
                y=y,
                categorical_mask=categorical_mask,
                cache=cache,
                offload=workspace if offload else None,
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


@onlyCUDA
def test_row_embedding_offload_memory(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SDM_OFFLOAD_ROWS_PER_CHUNK", "1024")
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
    x = torch.randn(2**17, 127, device=device)
    y = torch.randn(2**17, device=device)
    categorical_mask = torch.zeros(127, device=device, dtype=torch.bool)
    # The float16 tokens of the default path take 2 GiB:
    tokens_nbytes = 2**17 * (1 + 127) * 64 * 2

    torch.cuda.reset_peak_memory_stats(device)
    before = torch.cuda.memory_allocated(device)
    with (
        torch.no_grad(),
        torch.autocast("cuda", dtype=torch.float16),
        HostWorkspace(device) as workspace,
    ):
        encoder(
            x=x,
            y=y,
            categorical_mask=categorical_mask,
            cache=Cache(),
            offload=workspace,
        )
    assert (
        torch.cuda.max_memory_allocated(device) - before < tokens_nbytes // 4
    )


@onlyCUDA
def test_row_embedding_out_of_memory() -> None:
    device = torch.device("cuda", torch.cuda.current_device())
    encoder = RowEmbedding(
        num_classes=0,
        channels=16,
        num_layers=1,
        num_heads=2,
        group_size=3,
        num_frequencies=8,
        num_inducing_points=4,
        num_readout_tokens=2,
        device=device,
    )
    # The tokens of 2**22 rows and 1,022 columns take 256 GiB:
    x = torch.randn(1, 1022, device=device).expand(2**22, -1)
    y = torch.randn(2**22, device=device)
    categorical_mask = torch.zeros(1022, device=device, dtype=torch.bool)

    # Contexts point to offloading:
    with torch.no_grad(), pytest.raises(torch.OutOfMemoryError) as info:
        encoder(x, y, categorical_mask)
    assert "offload=True" in info.value.__notes__[0]

    # Query rows, which offloading does not cover, do not:
    cache = Cache()
    with torch.no_grad():
        encoder(x[:8], y[:8], categorical_mask, cache=cache)
    with torch.no_grad(), pytest.raises(torch.OutOfMemoryError) as info:
        encoder(x, y[:0], categorical_mask, cache=cache.freeze())
    assert not hasattr(info.value, "__notes__")
