# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from sdm._attention.backends import (
    FP8AttentionBackend,
    FP8QueryScaleAttentionBackend,
    SageAttentionBackend,
    TorchAttentionBackend,
)
from sdm._attention.kv_cache import KVCacheEntry
from sdm._attention.kv_cache_formats import Float8PerHead, Int8KeyFloat8Value
from sdm.nn import SDPA
from sdm.testing import onlyCUDA

_BACKENDS = [
    FP8AttentionBackend,
    FP8QueryScaleAttentionBackend,
    SageAttentionBackend,
]


@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("length", [1, 65])
@torch.inference_mode()
def test_plain_kv_policy(
    backend: type[FP8AttentionBackend | SageAttentionBackend], length: int
) -> None:
    query = torch.randn(2, 3, 2, 32)
    key = torch.randn(2, length, 2, 32)
    value = torch.randn_like(key)
    # No native kernel on CPU. Only an explicit choice permits PyTorch.
    for selection in [backend(), backend(plain_kv="error")]:
        with pytest.raises(RuntimeError, match="does not support"):
            SDPA(num_query_heads=2, attention_backend=selection)(
                query, key, value
            )

    sdpa = SDPA(num_query_heads=2, attention_backend=backend(plain_kv="torch"))
    reference = SDPA(num_query_heads=2)
    torch.testing.assert_close(
        actual=sdpa(query, key, value, is_causal=True),
        expected=reference(query, key, value, is_causal=True),
    )
    torch.testing.assert_close(
        actual=sdpa(query, key, value, return_lse=True),
        expected=reference(query, key, value, return_lse=True),
    )
    cache_format = sdpa.backend.kv_cache_format
    assert cache_format is not None
    entry = cache_format.quantize(KVCacheEntry(key=key, value=value))
    for k, v in [
        (entry.key, value),
        (key, entry.value),
        (entry.key, entry.value),
    ]:
        with pytest.raises(RuntimeError, match="does not support"):
            sdpa(query, k, v)


def test_torch_rejects_wrong_cache_format() -> None:
    query = torch.randn(2, 3, 2, 32)
    entry = KVCacheEntry(key=query, value=query)
    fp8, sage = Float8PerHead(), Int8KeyFloat8Value()
    for storage, other in [(fp8, sage), (sage, fp8)]:
        sdpa = SDPA(
            num_query_heads=2,
            attention_backend=TorchAttentionBackend(kv_cache_format=storage),
        )
        wrong = other.quantize(entry)
        with pytest.raises(RuntimeError, match="does not support"):
            sdpa(query, wrong.key, wrong.value)


@onlyCUDA
@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@torch.inference_mode()
def test_dynamic_kv(
    backend: type[FP8AttentionBackend | SageAttentionBackend],
    dtype: torch.dtype,
) -> None:
    pytest.importorskip("triton")
    if torch.cuda.get_device_capability() not in {
        (8, 9),
        (9, 0),
        (12, 0),
        (12, 1),
    }:
        pytest.skip("Quantized attention does not support this GPU")
    query = torch.randn(2, 7, 4, 32, device="cuda", dtype=dtype)
    key = torch.randn(2, 65, 2, 32, device="cuda", dtype=dtype)
    value = torch.randn_like(key)
    sdpa = SDPA(
        num_query_heads=4, num_key_value_heads=2, attention_backend=backend()
    )
    cache_format = sdpa.backend.kv_cache_format
    assert cache_format is not None
    entry = cache_format.quantize(KVCacheEntry(key=key, value=value))
    expected = sdpa(query, entry.key, entry.value)
    assert torch.equal(sdpa(query, key, value), expected)
    with pytest.raises(RuntimeError, match="does not support"):
        sdpa(query, key, value, is_causal=True)

    with pytest.raises(RuntimeError, match="does not support"):
        sdpa(query, key, value, return_lse=True)
    with pytest.raises(RuntimeError, match="does not support"):
        sdpa(query, key, value, attn_mask=query.new_zeros(1, 7, 65))

    sdpa.backend = backend(plain_kv="error")
    with pytest.raises(RuntimeError, match="does not support"):
        sdpa(query, key, value)
    assert torch.equal(sdpa(query, entry.key, entry.value), expected)

    sdpa.backend = backend(plain_kv="torch")
    assert torch.equal(sdpa(query, entry.key, entry.value), expected)
    with pytest.raises(RuntimeError, match="does not support"):
        sdpa(query, entry.key, entry.value, is_causal=True)
    other = (
        Float8PerHead()
        if backend is SageAttentionBackend
        else Int8KeyFloat8Value()
    )
    wrong = other.quantize(KVCacheEntry(key=key, value=value))
    with pytest.raises(RuntimeError, match="does not support"):
        sdpa(query, wrong.key, wrong.value)
    reference = SDPA(num_query_heads=4, num_key_value_heads=2)
    plain = reference(query, key, value)
    assert not torch.equal(plain, expected)
    torch.testing.assert_close(sdpa(query, key, value), plain)
