# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import io
from typing import cast

import pytest
import torch

from sdm.cache import (
    Cache,
    Float8PerHead,
    Int8KeyFloat8Value,
    KVCacheDType,
    KVCacheEntry,
    QuantizedTensor,
)
from sdm.testing import onlyCUDA, withCUDA


@withCUDA
def test_cache(device: torch.device) -> None:
    cache = Cache(foo="foo")
    assert len(cache) == 1
    cache["entry"] = KVCacheEntry(key=torch.randn(5), value=torch.randn(5))
    assert len(cache) == 2
    cache = cache.cpu()
    assert cast(KVCacheEntry, cache["entry"]).key.is_cpu
    assert cast(KVCacheEntry, cache["entry"]).value.is_cpu

    if device.type == "cuda":
        cache = cache.pin_memory()
        assert cast(KVCacheEntry, cache["entry"]).key.is_pinned()
        assert cast(KVCacheEntry, cache["entry"]).value.is_pinned()
        cache = cache.to(device, non_blocking=True)
        assert cast(KVCacheEntry, cache["entry"]).key.is_cuda
        assert cast(KVCacheEntry, cache["entry"]).value.is_cuda


def test_cache_size() -> None:
    cache = Cache(
        entry=KVCacheEntry(
            key=torch.ones(3, dtype=torch.float32),
            value=torch.ones(2, dtype=torch.int64),
        ),
        nested=[
            Cache(
                entry=KVCacheEntry(
                    key=torch.ones(5, dtype=torch.bool),
                    value=torch.ones(4, dtype=torch.float16),
                )
            )
        ],
    )

    assert cache.size() == 3 * 4 + 2 * 8 + 5 * 1 + 4 * 2


@withCUDA
@pytest.mark.parametrize("map_to_device", [False, True])
def test_cache_serialization(
    device: torch.device,
    map_to_device: bool,
) -> None:
    nested = Cache(
        entry=KVCacheEntry(
            key=torch.arange(6).view(2, 3), value=torch.ones(2, 3)
        )
    )
    if device.type == "cuda":
        nested = nested.pin_memory()
    cache = Cache(foo="foo", tensor=torch.arange(3), nested=nested).freeze()

    stream = io.BytesIO()
    torch.save(cache, stream)
    stream.seek(0)
    restored = torch.load(
        stream,
        map_location=device if map_to_device else None,
        weights_only=False,
    )

    assert restored is not cache
    assert restored["foo"] == "foo"
    assert restored.is_replaying
    restored_nested = cast(Cache, restored["nested"])
    assert restored_nested.is_replaying
    assert restored_nested.is_pinned() == (
        device.type == "cuda" and not map_to_device
    )
    assert not cast(torch.Tensor, restored["tensor"]).is_pinned()

    load_device = device if map_to_device else torch.device("cpu")
    expected_entry = cast(KVCacheEntry, nested["entry"])
    restored_entry = cast(KVCacheEntry, restored_nested["entry"])
    for actual, expected in (
        (
            cast(torch.Tensor, restored["tensor"]),
            cast(torch.Tensor, cache["tensor"]),
        ),
        (restored_entry.key, expected_entry.key),
        (restored_entry.value, expected_entry.value),
    ):
        assert actual.device == load_device
        torch.testing.assert_close(
            actual, expected.to(load_device), rtol=0, atol=0
        )


@onlyCUDA
def test_cache_serialization_without_cuda(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache = Cache(tensor=torch.arange(3).pin_memory())
    stream = io.BytesIO()
    torch.save(cache, stream)
    stream.seek(0)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    restored = torch.load(stream, map_location="cpu", weights_only=False)

    assert restored.is_recording
    assert restored.is_cpu
    assert not restored.is_pinned()
    torch.testing.assert_close(
        restored["tensor"], cache["tensor"], rtol=0, atol=0
    )


def test_kv_cache_entry_scales() -> None:
    x = torch.ones(2, 3, 1, 4)  # [B, KV, H, C]
    entry = Float8PerHead().quantize(KVCacheEntry(key=x, value=x))
    assert Cache(entry=entry).size() == 2 * 24 * 1 + 2 * 2 * 4

    entry = entry._replace(query_scale=torch.ones(2, 1, 1, 1))
    assert Cache(entry=entry).size() == 2 * 24 * 1 + 3 * 2 * 4
    query_scale = entry.to("meta").query_scale
    assert query_scale is not None
    assert query_scale.is_meta


def test_quantized_tensor_quantize_with_scale() -> None:
    x = torch.tensor([1.0, -2.0, 1000.0])
    quantized = QuantizedTensor.quantize(x, dim=-1, scale=torch.tensor([0.5]))
    torch.testing.assert_close(
        actual=quantized.dequantize(torch.float32),
        expected=torch.tensor([1.0, -2.0, 224.0]),
    )


def test_quantized_tensor_rejects_invalid_data() -> None:
    x = torch.randn(2, 3, 1, 4)
    with pytest.raises(ValueError, match="Expected FP8"):
        QuantizedTensor(qdata=x, scale=x)
    with pytest.raises(ValueError, match="Expected FP8"):
        QuantizedTensor(qdata=x.to(torch.float8_e4m3fn), scale=x.half())


def test_quantized_tensor_scale_products_stay_normal() -> None:
    x = torch.zeros(1, 4, 2, 8, dtype=torch.bfloat16)
    scale = QuantizedTensor.quantize(x, dim=(-3, -1)).scale
    assert (scale * scale).min() >= torch.finfo(torch.float32).tiny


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
        KVCacheDType.from_registry("fp8_per_head"), Float8PerHead
    )
    with pytest.raises(ValueError, match="Unsupported key/value cache dtype"):
        KVCacheDType.from_registry("unknown")


def test_kv_cache_dtype_list_registry() -> None:
    assert {None, "fp8_per_head", "int8_fp8"} <= set(
        KVCacheDType.list_registry()
    )


@pytest.mark.parametrize("rows", [5, 64, 100])
def test_cache_int8_fp8(rows: int) -> None:
    key = torch.randn(2, rows, 3, 8) + 4  # [B, KV, H, C]
    key[:, 64:] *= 4
    value = torch.randn(2, rows, 3, 8, requires_grad=True)
    entry = Int8KeyFloat8Value().quantize(KVCacheEntry(key=key, value=value))
    quantized_key = cast(QuantizedTensor, entry.key)
    quantized_value = cast(QuantizedTensor, entry.value)
    assert quantized_key.qdata.dtype == torch.int8
    assert quantized_value.qdata.dtype == torch.float8_e4m3fn
    assert not quantized_value.scale.requires_grad

    # Dequantized keys lack their mean, which softmax ignores:
    torch.testing.assert_close(
        actual=quantized_key.dequantize(torch.float32),
        expected=key - key.mean(dim=1, keepdim=True),
        atol=0.1,
        rtol=0,
    )
    torch.testing.assert_close(
        actual=quantized_value.dequantize(torch.float32),
        expected=value,
        atol=1e-2,
        rtol=2**-4,
    )
    assert isinstance(
        KVCacheDType.from_registry("int8_fp8"), Int8KeyFloat8Value
    )
