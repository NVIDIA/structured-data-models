# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from typing import cast

import pytest
import torch
import torch.nn.functional as F
from torch import Tensor

from sdm.cache import Float8PerHead, QuantizedTensor
from sdm.nn import SDPA
from sdm.nn.attention_backend import (
    AttentionBackend,
    FP8AttentionBackend,
    SageAttentionBackend,
    TorchAttentionBackend,
)
from sdm.testing import onlyCUDA


@pytest.mark.parametrize("num_key_value_heads", [4, 2])
@pytest.mark.parametrize("mask", [None, "seqused_key_value", "attn_mask"])
def test_torch_attention_backend(num_key_value_heads: int, mask: str) -> None:
    query = torch.randn(3, 5, 4, 8)  # [B, Q, Hq, C]
    key = torch.randn(3, 7, num_key_value_heads, 8)  # [B, KV, Hkv, C]
    value = torch.randn_like(key)
    seqused_key_value = attn_mask = expected_mask = None
    if mask == "seqused_key_value":
        seqused_key_value = torch.tensor([7, 3, 1], dtype=torch.int32)
        key_index = torch.arange(7)
        expected_mask = key_index < seqused_key_value[:, None, None, None]
    elif mask == "attn_mask":
        attn_mask = expected_mask = torch.rand(3, 4, 5, 7) > 0.5
        attn_mask[..., 0] = True

    expected = F.scaled_dot_product_attention(
        query=query.transpose(1, 2),
        key=key.transpose(1, 2),
        value=value.transpose(1, 2),
        attn_mask=expected_mask,
        scale=0.5,
        enable_gqa=True,
    ).transpose(1, 2)

    backend = TorchAttentionBackend()
    options = {
        "attn_mask": attn_mask,
        "seqused_key_value": seqused_key_value,
        "is_causal": False,
        "dropout_p": 0.0,
        "scale": 0.5,
    }
    assert backend.supports(query, key, value, **options)
    out = backend.forward(query, key, value, query_scale=None, **options)
    torch.testing.assert_close(out, expected)


class MyAttentionBackend(TorchAttentionBackend):
    def forward(
        self,
        query: Tensor,
        key: Tensor | QuantizedTensor,
        value: Tensor | QuantizedTensor,
        **kwargs: object,
    ) -> Tensor:
        return torch.zeros_like(query, dtype=cast(Tensor, value).dtype)


def test_sdpa_backend() -> None:
    query = torch.randn(2, 3, 5, 4, 8)  # [..., Q, Hq, C]
    key = torch.randn(2, 3, 7, 4, 8)  # [..., KV, Hkv, C]
    value = torch.randn_like(key)
    sdpa = SDPA(num_query_heads=4, attention_backend=MyAttentionBackend())
    fa3 = SDPA(num_query_heads=4, attention_backend="fa3")
    fp8_sdpa = SDPA(num_query_heads=4, attention_backend="fp8")

    assert sdpa(query, key, value).eq(0).all()
    with pytest.raises(RuntimeError, match="FlashAttention3Backend does not"):
        fa3(query, key, value, is_causal=True)
    with pytest.raises(RuntimeError, match="FP8AttentionBackend does not"):
        fp8_sdpa(query, key, value)
    with pytest.raises(ValueError, match="Unsupported attention backend"):
        SDPA(num_query_heads=4, attention_backend="unknown")

    # Backends that can't read quantized keys or values get them dequantized:
    torch_sdpa = SDPA(num_query_heads=4)
    fp8 = Float8PerHead()
    quantized_key = fp8.quantize(key)
    quantized_value = fp8.quantize(value)
    dequantized_key = quantized_key.dequantize(query.dtype)
    dequantized_value = quantized_value.dequantize(query.dtype)
    assert sdpa(query, quantized_key, quantized_value).eq(0).all()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = sdpa(query, quantized_key, quantized_value)

    assert out.dtype == torch.bfloat16
    torch.testing.assert_close(
        actual=torch_sdpa(query, quantized_key, quantized_value),
        expected=torch_sdpa(query, dequantized_key, dequantized_value),
    )
    torch.testing.assert_close(
        actual=torch_sdpa(query, key, quantized_value),
        expected=torch_sdpa(query, key, dequantized_value),
    )


def test_attention_backend_list_registry() -> None:
    names = AttentionBackend.list_registry()
    assert {"torch", "fa3", "fp8", "fp8_dynamic", "sageattention"} <= set(
        names
    )


@onlyCUDA
@pytest.mark.parametrize(
    ("channels", "context"),
    [(32, 513), (32, 32768), (64, 513), (128, 513), (128, 32768), (256, 513)],
)
def test_fp8_attention_backend(channels: int, context: int) -> None:
    pytest.importorskip("triton")
    capability = torch.cuda.get_device_capability()
    if capability not in {(8, 9), (9, 0), (12, 0), (12, 1)}:
        pytest.skip("FP8AttentionBackend does not support this GPU")
    query = torch.randn(
        2, 129, 8, channels, device="cuda", dtype=torch.float16
    )
    key = torch.randn(
        2, context, 2, channels, device="cuda", dtype=torch.float16
    )
    value = torch.randn_like(key)
    # Give each batch element and head its own magnitude, so that a mixed-up
    # scale changes the output:
    query *= torch.linspace(0.25, 1, 16, device="cuda").view(2, 1, 8, 1)
    key *= key.new_tensor([0.5, 1, 0.25, 0.75]).view(2, 1, 2, 1)
    value *= value.new_tensor([0.01, 1, 100, 0.1]).view(2, 1, 2, 1)
    fp8 = Float8PerHead()
    quantized_key, quantized_value = fp8.quantize(key), fp8.quantize(value)
    options = {
        "attn_mask": None,
        "seqused_key_value": None,
        "is_causal": False,
        "dropout_p": 0.0,
        "scale": None,
    }
    backend = FP8AttentionBackend()
    assert not backend.supports(query, key, value, **options)
    assert not backend.supports(query, quantized_key, value, **options)
    assert not backend.supports(
        query=query,
        key=QuantizedTensor.quantize(key, dim=(0, 1, 2, 3)),
        value=quantized_value,
        **options,
    )
    assert not backend.supports(
        query=query.detach().requires_grad_(),
        key=quantized_key,
        value=quantized_value,
        **options,
    )
    assert not backend.supports(
        query=query,
        key=fp8.quantize(key.detach().requires_grad_()),
        value=quantized_value,
        **options,
    )
    supports = torch.compile(backend.supports, fullgraph=True)
    assert not supports(
        query=query,
        key=quantized_key,
        value=quantized_value,
        **options,
    )
    assert backend.supports(
        query=query,
        key=quantized_key,
        value=quantized_value,
        **options,
    )

    with torch.inference_mode():
        out = backend.forward(
            query=query,
            key=quantized_key,
            value=quantized_value,
            query_scale=None,
            **options,
        )
        expected = TorchAttentionBackend().forward(
            query=query,
            key=quantized_key.dequantize(query.dtype),
            value=quantized_value.dequantize(query.dtype),
            query_scale=None,
            **options,
        )

    assert out.dtype == expected.dtype
    # Relative errors per batch element and head:
    error = (out.float() - expected.float()).square().mean(dim=(1, 3)).sqrt()
    norm = expected.float().square().mean(dim=(1, 3)).sqrt()
    assert error.div(norm).max() < 0.08


@onlyCUDA
def test_fp8_attention_backend_query_scale() -> None:
    pytest.importorskip("triton")
    capability = torch.cuda.get_device_capability()
    if capability not in {(8, 9), (9, 0), (12, 0), (12, 1)}:
        pytest.skip("FP8AttentionBackend does not support this GPU")
    query = torch.randn(2, 129, 8, 64, device="cuda", dtype=torch.float16)
    key = torch.randn(2, 513, 2, 64, device="cuda", dtype=torch.float16)
    fp8 = Float8PerHead()
    options = {
        "key": fp8.quantize(key),
        "value": fp8.quantize(torch.randn_like(key)),
        "attn_mask": None,
        "seqused_key_value": None,
        "is_causal": False,
        "dropout_p": 0.0,
        "scale": None,
    }
    query_scale = torch.full((2, 1, 8, 1), 1e-3, device="cuda")
    backend = FP8AttentionBackend()
    dynamic = AttentionBackend.from_registry("fp8_dynamic")

    with torch.inference_mode():
        expected = backend.forward(query, query_scale=None, **options)
        torch.testing.assert_close(
            actual=dynamic.forward(query, query_scale=query_scale, **options),
            expected=expected,
        )
        out = backend.forward(query, query_scale=query_scale, **options)

    assert not out.equal(expected)


@onlyCUDA
def test_sageattention_backend() -> None:
    pytest.importorskip("sageattention")
    # FP32 queries, as after query normalization under autocast, and a
    # partial last block of keys:
    query = torch.randn(2, 129, 8, 64, device="cuda")
    key = torch.randn(2, 65, 2, 64, device="cuda", dtype=torch.float16)
    value = torch.randn_like(key)
    options = {
        "attn_mask": None,
        "seqused_key_value": None,
        "is_causal": False,
        "dropout_p": 0.0,
        "scale": None,
    }
    backend = SageAttentionBackend()
    assert not backend.supports(query, key, value, **options)

    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        if not backend.supports(query, key, value, **options):
            pytest.skip("SageAttention 2 is not available for this GPU")
        assert not backend.supports(
            query,
            key,
            value,
            attn_mask=None,
            seqused_key_value=None,
            is_causal=True,
            dropout_p=0.0,
            scale=None,
        )
        out = backend.forward(query, key, value, query_scale=None, **options)
        expected = TorchAttentionBackend().forward(
            query, key, value, query_scale=None, **options
        )

    assert out.dtype == expected.dtype
    error = (out.float() - expected.float()).square().mean().sqrt()
    assert error / expected.float().square().mean().sqrt() < 0.08
