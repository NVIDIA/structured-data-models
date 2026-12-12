# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import gc

import pytest
import torch

from sdm.cache import Cache
from sdm.models.kumo.tabular.row_embedding import RowEmbedding
from sdm.offload import HostWorkspace
from sdm.testing import onlyCUDA, withCUDA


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
    tokens_nbytes = 2**17 * (1 + 127) * 64 * 2

    def host_memory() -> int:
        return torch.cuda.host_memory_stats()["allocated_bytes.current"]

    gc.collect()
    torch.accelerator.empty_host_cache()
    host_before = host_memory()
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
    assert host_memory() == host_before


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
    x = torch.randn(1, 1022, device=device).expand(2**22, -1)
    y = torch.randn(2**22, device=device)
    categorical_mask = torch.zeros(1022, device=device, dtype=torch.bool)

    with torch.no_grad(), pytest.raises(torch.OutOfMemoryError) as info:
        encoder(x, y, categorical_mask)
    assert "offload=True" in info.value.__notes__[0]

    cache = Cache()
    with torch.no_grad():
        encoder(x[:8], y[:8], categorical_mask, cache=cache)
    with torch.no_grad(), pytest.raises(torch.OutOfMemoryError) as info:
        encoder(x, y[:0], categorical_mask, cache=cache.freeze())
    assert not hasattr(info.value, "__notes__")
