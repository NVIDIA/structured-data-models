# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from sdm._attention.kv_cache_formats import KVCacheFormat


def test_kv_cache_format_list_registry() -> None:
    names = set(KVCacheFormat.list_registry())
    assert {None, "fp8_per_head", "int8_key_fp8_value"} <= names
