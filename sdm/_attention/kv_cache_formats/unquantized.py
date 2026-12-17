# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from sdm._attention.kv_cache import KVCacheEntry
from sdm._attention.kv_cache_formats.base import KVCacheFormat


@KVCacheFormat.register(None)
class Unquantized(KVCacheFormat):
    r"""Stores key/value projections as they are."""

    def quantize(self, entry: KVCacheEntry) -> KVCacheEntry:
        return entry._apply_tensor(lambda tensor: tensor.contiguous())
