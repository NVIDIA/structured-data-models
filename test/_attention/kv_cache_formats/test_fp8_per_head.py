# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from typing import cast

import pytest
import torch

from sdm._attention.kv_cache import KVCacheEntry, QuantizedTensor
from sdm._attention.kv_cache_formats import Float8PerHead, KVCacheFormat


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_cache_fp8_per_head(dtype: torch.dtype) -> None:
    key = torch.randn(2, 5, 3, 4, dtype=dtype) + 10  # [B, KV, H, C]
    value = torch.randn(2, 5, 3, 4, dtype=dtype)
    entry = Float8PerHead().quantize(KVCacheEntry(key=key, value=value))
    quantized_key = cast(QuantizedTensor, entry.key)
    quantized_value = cast(QuantizedTensor, entry.value)
    assert quantized_key.qdata.dtype == torch.float8_e4m3fn
    assert quantized_key.scale.size() == (2, 1, 3, 1)
    assert quantized_value.scale.size() == (2, 1, 3, 1)

    # Keys lose their mean over rows, which softmax attention ignores:
    torch.testing.assert_close(
        actual=quantized_key.dequantize(dtype),
        expected=key - key.mean(dim=1, keepdim=True),
        rtol=2**-4,
        atol=1e-2,
    )
    torch.testing.assert_close(
        actual=quantized_value.dequantize(dtype),
        expected=value,
        rtol=2**-4,
        atol=1e-2,
    )

    assert isinstance(
        KVCacheFormat.from_registry("fp8_per_head"), Float8PerHead
    )
