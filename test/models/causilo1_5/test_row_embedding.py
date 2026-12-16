# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import torch

from sdm.cache import Cache
from sdm.models.causilo1_5.row_embedding import RowEmbedding
from sdm.testing import onlyCUDA, withCUDA


def _build(device: torch.device | str) -> RowEmbedding:
    return RowEmbedding(
        num_classes=0,
        channels=16,
        num_layers=2,
        num_col_heads=2,
        num_row_heads=2,
        num_frequencies=2,
        num_rank_frequencies=2,
        num_inducing_points=4,
        num_readout_tokens=2,
        device=device,
    )


@withCUDA
def test_row_embedding(device: torch.device) -> None:
    encoder = _build(device)
    x = torch.randn(2, 5, 3, device=device)
    x[0, 0, 0] = torch.nan
    x[0, 4, 1] = torch.nan
    x[1, 1, 2] = torch.nan
    x[1, 3, 0] = torch.nan
    y = torch.randn(2, 3, device=device)

    with torch.no_grad():
        expected = encoder(x, y)
    torch.testing.assert_close(encoder(x, y), expected, atol=1e-5, rtol=1e-5)
    assert expected.size() == (2, 5, 32)
    assert expected.device == device

    cache = Cache()
    with torch.no_grad():
        encoder(x[:, :3], y, cache=cache)
        out = encoder(x[:, 3:], y[:, :0], cache=cache.freeze())
    assert out.size() == (2, 2, 32)
    assert out.device == device
    torch.testing.assert_close(out, expected[:, 3:], atol=1e-5, rtol=1e-5)


@onlyCUDA
def test_row_embedding_autocast() -> None:
    encoder = _build("cuda")
    x = torch.randn(2, 5, 3, device="cuda")
    y = torch.randn(2, 3, device="cuda")

    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        out = encoder(x, y)

    assert out.dtype == torch.float32
