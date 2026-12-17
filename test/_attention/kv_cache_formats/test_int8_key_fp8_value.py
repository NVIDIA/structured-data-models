# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from typing import cast

import pytest
import torch

from sdm._attention.kv_cache import (
    Float8Tensor,
    Int8Tensor,
    KVCacheEntry,
    QuantizedTensor,
)
from sdm._attention.kv_cache_formats import Int8KeyFloat8Value, KVCacheFormat


@pytest.mark.parametrize("rows", [5, 64, 100])
def test_cache_int8_key_fp8_value(rows: int) -> None:
    key = torch.randn(2, rows, 3, 8) + 4  # [B, KV, H, C]
    key[:, 64:] *= 4
    value = torch.randn(2, rows, 3, 8, requires_grad=True)
    entry = Int8KeyFloat8Value().quantize(KVCacheEntry(key=key, value=value))
    quantized_key = cast(QuantizedTensor, entry.key)
    quantized_value = cast(QuantizedTensor, entry.value)
    assert isinstance(quantized_key, Int8Tensor)
    assert isinstance(quantized_value, Float8Tensor)
    assert not quantized_value.scale.requires_grad
    assert quantized_value.qdata.float().abs().max() <= 2.25

    # Keys lose their mean over rows, which softmax attention ignores:
    torch.testing.assert_close(
        actual=quantized_key.dequantize(torch.float32),
        expected=key - key.mean(dim=1, keepdim=True),
        # Rounding to the nearest step errs by up to half a scale:
        atol=float(quantized_key.scale.max()) / 2 * 1.01,
        rtol=0,
    )
    torch.testing.assert_close(
        actual=quantized_value.dequantize(torch.float32),
        expected=value,
        atol=1e-2,
        rtol=2**-4,
    )
    assert isinstance(
        KVCacheFormat.from_registry("int8_key_fp8_value"), Int8KeyFloat8Value
    )
