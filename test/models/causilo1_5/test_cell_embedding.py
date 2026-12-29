# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from sdm.cache import Cache
from sdm.models.causilo1_5.cell_embedding import CellEmbedding
from sdm.testing import withCUDA


@withCUDA
def test_cell_embedding(device: torch.device) -> None:
    module = CellEmbedding(
        channels=8,
        num_frequencies=2,
        num_rank_frequencies=2,
        device=device,
    )
    x = torch.randn(2, 6, 4, device=device)
    x[0, 0, 0] = torch.nan
    x[0, 1, 1] = torch.nan
    x[0, 4, 2] = torch.nan
    x[1, :3, 3] = torch.nan

    expected = module(x, train_size=3)
    with torch.no_grad():
        out = module(x, train_size=3, cache=Cache())
        buffer = out.new_empty((2, 6, 5, 8))[..., 1:, :]
        chunked = module(
            x=x,
            train_size=3,
            batch_size_limit=8,
            out=buffer,
        )
    assert out.size() == (2, 6, 4, 8)
    assert out.device == device
    assert out.isfinite().all()
    assert chunked is buffer
    torch.testing.assert_close(out, expected)
    torch.testing.assert_close(chunked, expected)


@pytest.mark.parametrize("compiled", [False, True])
@torch.no_grad()
def test_cell_count_cache(
    compiled: bool, request: pytest.FixtureRequest
) -> None:
    if compiled:
        request.getfixturevalue("compilation")

    module = CellEmbedding(
        channels=8, num_frequencies=2, num_rank_frequencies=2
    )
    x = torch.tensor(
        [
            [1.0, torch.inf, torch.nan],
            [torch.nan, -torch.inf, torch.nan],
            [2.0, 3.0, torch.nan],
            [1.5, 4.0, 0.0],
        ]
    )
    expected = module(x, train_size=3)
    cache = Cache()
    module(x[:3], train_size=3, cache=cache)
    ecdf = cache["cell_ecdf"]
    count = cache["cell_count"]
    assert isinstance(ecdf, torch.Tensor)
    assert isinstance(count, torch.Tensor)
    assert count.dtype == torch.int64
    assert count.equal(ecdf.isfinite().sum(dim=-1, keepdim=True))

    replay = (
        torch.compile(module, backend="eager", fullgraph=True)
        if compiled
        else module
    )
    assert replay(x, cache=cache.freeze()).equal(expected)

    # Only an int64 count should override the ECDF-derived ranks.
    zeros = torch.zeros_like(count)
    override = Cache(cell_ecdf=ecdf, cell_count=zeros)
    assert not replay(x, cache=override.freeze()).equal(expected)
    invalid = Cache(cell_ecdf=ecdf, cell_count=zeros.float())
    assert replay(x, cache=invalid.freeze()).equal(expected)
    legacy = Cache(cell_ecdf=ecdf)
    assert replay(x, cache=legacy.freeze()).equal(expected)
