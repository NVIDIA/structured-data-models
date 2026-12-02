# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from typing import cast

import torch

from sdm.cache import Cache, KVCacheEntry
from sdm.models.tabfm.icl import ICLBlock


def test_icl_block_fp8_query_scales() -> None:
    block = ICLBlock(
        num_classes=3,
        out_channels=3,
        channels=8,
        num_layers=2,
        num_heads=2,
    )
    cache = Cache(kv_cache_dtype="fp8_per_head")
    with torch.no_grad():
        out = block(
            x=torch.randn(2, 3, 8),
            y=torch.randint(3, (2, 3)),
            cache=cache,
        )

    assert out.size() == (2, 0, 3)
    assert cache.size() > 0
    for entry in cache.values():
        assert cast(KVCacheEntry, entry).query_scale is not None
