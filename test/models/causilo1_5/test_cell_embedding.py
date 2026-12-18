# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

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
