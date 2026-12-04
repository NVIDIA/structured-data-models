# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from typing import cast

import pytest
import torch

from sdm.cache import Cache, KVCacheEntry
from sdm.models.kumo.tabular.icl import ICLBlock
from sdm.nn.attention_backend import TorchAttentionBackend
from sdm.testing import onlyCUDA, withCUDA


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


@pytest.mark.parametrize("train_size", [None, [3, 5]])
def test_icl_block_fp8_query_scales(train_size: list[int] | None) -> None:
    backend = TorchAttentionBackend()
    backend.use_query_scale = True
    blocks = [
        ICLBlock(
            num_classes=3,
            out_channels=4,
            channels=8,
            num_layers=num_layers,
            num_heads=2,
            num_key_value_heads_for_query=1,
            attention_backend=backend,
        )
        for num_layers in (2, 3)
    ]
    for parameter in blocks[0].parameters():
        torch.nn.init.normal_(parameter, std=0.1)
    blocks[1].load_state_dict(blocks[0].state_dict(), strict=False)
    x = torch.randn(2, 8, 8)
    y = torch.randint(3, (2, 8))
    caches = [Cache(kv_cache_dtype="fp8_per_head") for _ in blocks]
    with torch.no_grad():
        for block, cache in zip(blocks, caches, strict=True):
            block(
                x.clone(),
                y,
                cache=cache,
                train_size=None
                if train_size is None
                else torch.tensor(train_size, dtype=torch.int32),
            )

    # The last layer stores the scale it stores as a middle layer.
    assert len(caches[0]) == 2
    for key, entry in caches[0].items():
        torch.testing.assert_close(
            actual=cast(KVCacheEntry, entry).query_scale,
            expected=cast(KVCacheEntry, caches[1][key]).query_scale,
        )


@onlyCUDA
@pytest.mark.parametrize(
    ("attention_backend", "stored"),
    [("fp8", True), ("fp8_dynamic", False)],
)
def test_icl_block_fp8_attention_backend_query_scales(
    attention_backend: str,
    stored: bool,
) -> None:
    pytest.importorskip("triton")
    capability = torch.cuda.get_device_capability()
    if capability not in {(8, 9), (9, 0), (12, 0), (12, 1)}:
        pytest.skip("FP8AttentionBackend does not support this GPU")
    block = ICLBlock(
        num_classes=3,
        out_channels=4,
        channels=64,
        num_layers=2,
        num_heads=2,
        attention_backend=attention_backend,
        device="cuda",
    )
    cache = Cache(kv_cache_dtype="fp8_per_head")
    with torch.no_grad():
        block(
            torch.randn(2, 8, 64, device="cuda"),
            torch.randint(3, (2, 8), device="cuda"),
            cache=cache,
        )

    assert [
        cast(KVCacheEntry, entry).query_scale is not None
        for entry in cache.values()
    ] == [stored, stored]
