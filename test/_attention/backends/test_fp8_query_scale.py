# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from typing import cast

import pytest
import torch
from torch import Tensor

from sdm._attention.backends import AttentionBackend
from sdm._attention.kv_cache import KVCacheEntry
from sdm._attention.kv_cache_formats import Float8PerHead
from sdm.testing import onlyCUDA


@onlyCUDA
def test_fp8_attention_backend_query_scale() -> None:
    pytest.importorskip("triton")
    capability = torch.cuda.get_device_capability()
    if capability not in {(8, 9), (9, 0), (10, 7), (12, 0), (12, 1)}:
        pytest.skip("FP8QueryScaleAttentionBackend does not support this GPU")
    query = torch.randn(2, 129, 8, 64, device="cuda", dtype=torch.float16)
    key = torch.randn(2, 513, 2, 64, device="cuda", dtype=torch.float16)
    entry = Float8PerHead().quantize(
        entry=KVCacheEntry(key=key, value=torch.randn_like(key))
    )
    options = {
        "key": entry.key,
        "value": entry.value,
        "attn_mask": None,
        "seqused_key_value": None,
        "is_causal": False,
        "dropout_p": 0.0,
        "scale": None,
        "return_lse": False,
    }
    query_scale = torch.full((2, 1, 8, 1), 1e-3, device="cuda")
    backend = AttentionBackend.from_registry("fp8_query_scale")
    dynamic = AttentionBackend.from_registry("fp8")

    with torch.inference_mode():
        expected = cast(
            Tensor, backend.forward(query, query_scale=None, **options)
        )
        torch.testing.assert_close(
            actual=dynamic.forward(query, query_scale=query_scale, **options),
            expected=expected,
        )
        out = cast(
            Tensor, backend.forward(query, query_scale=query_scale, **options)
        )

    assert not out.equal(expected)
