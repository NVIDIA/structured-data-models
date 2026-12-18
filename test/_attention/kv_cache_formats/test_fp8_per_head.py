# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import io
from typing import cast

import pytest
import torch

from sdm._attention.kv_cache import (
    Float8Tensor,
    KVCacheEntry,
    QuantizedTensor,
    _PackedFloat8Value,
)
from sdm._attention.kv_cache_formats import (
    Float8PerHead,
    Float8PerHeadPacked,
    KVCacheFormat,
)
from sdm.cache import Cache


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


@pytest.mark.parametrize(
    "shape", [(17, 2, 4), (2, 32, 2, 4), (2, 3, 17, 2, 4)]
)
def test_cache_fp8_per_head_packed(shape: tuple[int, ...]) -> None:
    entry = KVCacheEntry(
        key=torch.randn(shape),
        value=torch.randn(shape),
        query_scale=torch.rand(*shape[:-3], 1, 4, 1),
    )
    packed = KVCacheFormat.from_registry("fp8_per_head_packed")
    assert isinstance(packed, Float8PerHeadPacked)
    packed_entry = packed.quantize(entry)
    reference = Float8PerHead().quantize(entry)
    assert packed_entry.query_scale is entry.query_scale

    for expected, actual in (
        (reference.key, packed_entry.key),
        (reference.value, packed_entry.value),
    ):
        assert isinstance(expected, Float8Tensor)
        assert isinstance(actual, Float8Tensor)
        assert expected.size() == actual.size()
        assert torch.equal(
            expected.qdata.view(torch.uint8),
            actual.qdata.view(torch.uint8),
        )
        assert torch.equal(expected.scale, actual.scale)
        assert torch.equal(
            expected.dequantize(torch.bfloat16),
            actual.dequantize(torch.bfloat16),
        )
    assert isinstance(packed_entry.key, Float8Tensor)
    assert packed_entry.key.qdata.transpose(-3, -2).is_contiguous()
    assert isinstance(packed_entry.value, _PackedFloat8Value)
    v = packed_entry.value.padded_qdata.movedim(-3, -1)
    assert v.is_contiguous()
    assert v.size(-1) == (shape[-3] // 16 + 1) * 16
    assert not v[..., shape[-3] :].view(torch.uint8).any()

    stream = io.BytesIO()
    torch.save(Cache(entry=packed_entry).freeze(), stream)
    stream.seek(0)
    restored = cast(
        KVCacheEntry, torch.load(stream, weights_only=False)["entry"]
    )
    assert isinstance(restored.value, _PackedFloat8Value)
    assert restored.value.size() == packed_entry.value.size()
    assert restored.value.qdata.stride() == packed_entry.value.qdata.stride()
    assert (
        restored.value.qdata.data_ptr()
        == restored.value.padded_qdata.data_ptr()
    )
    assert torch.equal(
        restored.value.qdata.view(torch.uint8),
        packed_entry.value.qdata.view(torch.uint8),
    )
