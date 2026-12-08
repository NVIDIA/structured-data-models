# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from typing import cast

import torch

from sdm.cache import Cache, Float8PerHead, KVCacheEntry
from sdm.models.tabfm.icl import ICLBlock
from sdm.nn.attention_backend import TorchAttentionBackend


def test_icl_block_fp8_query_scales() -> None:
    backend = TorchAttentionBackend()
    backend.use_query_scale = True
    layers = [f"icl.{i}" for i in range(3)]
    blocks = [
        ICLBlock(
            num_classes=3,
            out_channels=4,
            channels=8,
            num_layers=num_layers,
            num_heads=2,
            attention_backend=dict.fromkeys(layers, backend),
        )
        for num_layers in (2, 3)
    ]
    for parameter in blocks[0].parameters():
        torch.nn.init.normal_(parameter, std=0.1)
    blocks[1].load_state_dict(blocks[0].state_dict(), strict=False)
    x = torch.randn(2, 3, 8)
    y = torch.randint(3, (2, 3))
    caches = [
        Cache(kv_cache_format=dict.fromkeys(layers, Float8PerHead()))
        for _ in blocks
    ]
    with torch.no_grad():
        for block, cache in zip(blocks, caches, strict=True):
            block(x.clone(), y, cache=cache)

    # The last layer stores the scale it stores as a middle layer.
    assert len(caches[0]) == 2
    for key, entry in caches[0].items():
        query_scale = cast(KVCacheEntry, entry).query_scale
        assert query_scale is not None
        torch.testing.assert_close(
            actual=query_scale,
            expected=cast(KVCacheEntry, caches[1][key]).query_scale,
        )
