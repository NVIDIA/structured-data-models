# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from typing import cast

import pytest
import torch

from sdm.cache import Cache, KVCacheEntry
from sdm.models.kumo.tabular.icl import ICLBlock, _pack_fp8_entry
from sdm.testing import withCUDA


@withCUDA
@pytest.mark.parametrize(
    ("num_classes", "out_channels"),
    [(3, 4), (0, 5)],
)
@pytest.mark.parametrize(
    "num_key_value_heads_for_query",
    [
        pytest.param(None, id="mha"),
        pytest.param(1, id="mqa"),
    ],
)
def test_icl_block(
    device: torch.device,
    num_classes: int,
    out_channels: int,
    num_key_value_heads_for_query: int | None,
) -> None:
    block = ICLBlock(
        num_classes=num_classes,
        out_channels=out_channels,
        channels=8,
        num_layers=3,
        num_heads=2,
        device=device,
        num_key_value_heads_for_query=num_key_value_heads_for_query,
    )
    for parameter in block.parameters():
        torch.nn.init.normal_(parameter, std=0.1)
    x = torch.randn(2, 5, 8, device=device)
    if num_classes == 0:
        y = torch.tensor(
            [[0.5, -1.0, 2.0], [1.5, 0.25, -0.75]],
            device=device,
        )
    else:
        y = torch.randint(num_classes, (2, 3), device=device)

    with torch.no_grad():
        out = block(x.clone(), y)

    assert out.size() == (2, 2, out_channels)
    assert out.dtype == x.dtype
    assert out.device == device

    if num_key_value_heads_for_query is not None:
        mha = ICLBlock(
            num_classes=num_classes,
            out_channels=out_channels,
            channels=8,
            num_layers=3,
            num_heads=2,
            device=device,
        )
        mha.load_state_dict(block.state_dict())
        with torch.no_grad():
            assert not torch.allclose(mha(x.clone(), y), out)

    cache = Cache()
    with torch.no_grad():
        fit_out = block(x[..., :3, :].clone(), y, cache=cache)
        replayed = block(
            x[..., 3:, :].clone(),
            y[..., :0],
            cache=cache.freeze(),
        )

    assert fit_out.size() == (2, 0, out_channels)
    assert cache.size() > 0
    torch.testing.assert_close(replayed, out, atol=1e-4, rtol=1e-4)


def test_icl_block_fp8_query_scales() -> None:
    block = ICLBlock(
        num_classes=3,
        out_channels=4,
        channels=8,
        num_layers=3,
        num_heads=2,
        num_key_value_heads_for_query=1,
    )
    x = torch.randn(2, 3, 8)
    y = torch.randint(3, (2, 3))
    cache = Cache(kv_cache_dtype="fp8_per_head")
    with torch.no_grad():
        out = block(x, y, cache=cache)

    assert out.size() == (2, 0, 4)
    assert len(cache) == 3
    for entry in cache.values():
        query_scale = cast(KVCacheEntry, entry).query_scale
        assert query_scale is not None
        assert query_scale.size() == (2, 1, 2, 1)


def test_packed_fp8_entry_preserves_query_scales() -> None:
    block = ICLBlock(
        num_classes=3,
        out_channels=4,
        channels=8,
        num_layers=1,
        num_heads=2,
    )
    cache = Cache(kv_cache_dtype="fp8_per_head")
    with torch.no_grad():
        block(torch.randn(1, 3, 8), torch.tensor([[0, 1, 2]]), cache=cache)

    entry = cast(KVCacheEntry, cache["icl_block.layer0"])
    packed = _pack_fp8_entry(entry, heads=1)
    assert packed.key.size(-2) == packed.value.size(-2) == 1
    assert packed.query_scale is not None
    assert packed.query_scale.shape == (1, 1, 2, 1)
    torch.testing.assert_close(packed.query_scale, entry.query_scale)
