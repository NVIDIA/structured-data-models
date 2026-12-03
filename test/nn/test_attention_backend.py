# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
from typing import cast

import pytest
import torch
import torch.nn.functional as F
from torch import Tensor

from sdm.cache import (
    Float8PerHead,
    Float8Tensor,
    Int8KeyFloat8Value,
    Int8Tensor,
    KVCacheEntry,
    QuantizedTensor,
)
from sdm.nn import SDPA
from sdm.nn.attention_backend import (
    AttentionBackend,
    FP8AttentionBackend,
    SageAttentionBackend,
    TorchAttentionBackend,
)
from sdm.testing import onlyCUDA, withCUDA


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


def reference_with_lse(
    query: Tensor,  # [B, Q, Hq, C]
    key: Tensor,  # [B, KV, Hkv, C]
    value: Tensor,  # [B, KV, Hkv, Cv]
    scale: float,
) -> tuple[Tensor, Tensor]:  # [B, Q, Hq, Cv], [B, Q, Hq]
    query, key, value = query.float(), key.float(), value.float()
    groups = query.size(-2) // key.size(-2)
    key = key.repeat_interleave(groups, dim=-2)
    value = value.repeat_interleave(groups, dim=-2)
    logits = torch.einsum("bqhc,bkhc->bhqk", query, key).mul(scale)
    out = torch.einsum("bhqk,bkhc->bqhc", logits.softmax(dim=-1), value)
    return out, logits.logsumexp(dim=-1).transpose(1, 2)


@withCUDA
@pytest.mark.parametrize(
    "dtype", [torch.float32, torch.float16, torch.bfloat16]
)
@pytest.mark.parametrize("num_key_value_heads", [4, 2])
@pytest.mark.parametrize("channels", [8, 6])
def test_torch_attention_backend_with_lse(
    device: torch.device,
    dtype: torch.dtype,
    num_key_value_heads: int,
    channels: int,
) -> None:
    # Recent GPUs decline 6 channels in the efficient kernel and fall back:
    query = torch.randn(3, 37, 4, channels, dtype=dtype, device=device)
    key = torch.randn(
        3, 11, num_key_value_heads, channels, dtype=dtype, device=device
    )
    value = torch.randn(
        3, 11, num_key_value_heads, 16, dtype=dtype, device=device
    )

    backend = TorchAttentionBackend()
    assert backend.supports_with_lse(query, key, value, scale=0.3)
    out, lse = backend.forward_with_lse(query, key, value, scale=0.3)

    assert out.dtype in {dtype, torch.float32}
    assert lse.dtype == torch.float32
    expected_out, expected_lse = reference_with_lse(query, key, value, 0.3)
    tol = {torch.float32: 1e-4, torch.float16: 2e-3, torch.bfloat16: 2e-2}
    torch.testing.assert_close(
        actual=out.float(),
        expected=expected_out,
        rtol=tol[dtype],
        atol=tol[dtype],
    )
    torch.testing.assert_close(
        actual=lse, expected=expected_lse, rtol=tol[dtype], atol=tol[dtype]
    )


@withCUDA
def test_torch_attention_backend_with_lse_autocast(
    device: torch.device,
) -> None:
    query = torch.randn(3, 5, 4, 8, device=device)
    key = torch.randn(3, 11, 2, 8, device=device)
    value = torch.randn(3, 11, 2, 8, device=device)

    with torch.autocast(device.type, dtype=torch.bfloat16):
        out, lse = TorchAttentionBackend().forward_with_lse(
            query=query, key=key, value=value, scale=None
        )

    assert out.dtype in {torch.bfloat16, torch.float32}
    assert lse.dtype == torch.float32
    # Attention runs in bfloat16 or float32 under autocast:
    expected_out, expected_lse = reference_with_lse(
        query=query.to(out.dtype),
        key=key.to(out.dtype),
        value=value.to(out.dtype),
        scale=8**-0.5,
    )
    torch.testing.assert_close(out.float(), expected_out, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(lse, expected_lse, rtol=2e-2, atol=2e-2)


@onlyCUDA
def test_torch_attention_backend_with_lse_large_batch() -> None:
    query = torch.randn(65_537, 3, 1, 8, device="cuda", dtype=torch.float16)
    key = torch.randn(65_537, 2, 1, 8, device="cuda", dtype=torch.float16)
    value = torch.randn_like(key)

    with torch.inference_mode():
        out, lse = TorchAttentionBackend().forward_with_lse(
            query=query, key=key, value=value, scale=None
        )

    expected_out, expected_lse = reference_with_lse(
        query=query, key=key, value=value, scale=8**-0.5
    )
    torch.testing.assert_close(out.float(), expected_out, rtol=2e-3, atol=2e-3)
    torch.testing.assert_close(lse, expected_lse, rtol=2e-3, atol=2e-3)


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
    quantized = Float8PerHead().quantize(KVCacheEntry(key=key, value=value))
    quantized_key = cast(QuantizedTensor, quantized.key)
    quantized_value = cast(QuantizedTensor, quantized.value)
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
    int8_key = Int8Tensor(
        qdata=key.round().clamp(-127, 127).to(torch.int8),
        scale=torch.rand(2, 3, 2, 4, 1),  # One per 4 rows: [..., 2, H, 1]
        block_size=4,
    )
    torch.testing.assert_close(
        actual=torch_sdpa(query, int8_key, value),
        expected=torch_sdpa(query, int8_key.dequantize(query.dtype), value),
    )


def test_attention_backend_list_registry() -> None:
    names = AttentionBackend.list_registry()
    assert {"torch", "fa3", "fp8", "fp8_dynamic", "sage"} <= set(names)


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
    quantized = Float8PerHead().quantize(KVCacheEntry(key=key, value=value))
    quantized_key = cast(QuantizedTensor, quantized.key)
    quantized_value = cast(QuantizedTensor, quantized.value)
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
        key=Float8Tensor.quantize(key, dim=(0, 1, 2, 3)),
        value=quantized_value,
        **options,
    )
    assert not backend.supports(
        query=query,
        key=Int8Tensor(
            qdata=key.to(torch.int8),
            scale=quantized_key.scale,
            block_size=context,
        ),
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
        key=Float8Tensor.quantize(
            tensor=key.detach().requires_grad_(), dim=(-3, -1)
        ),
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
@pytest.mark.parametrize(
    ("channels", "context"), [(32, 513), (64, 8193), (64, 512), (128, 40)]
)
def test_sage_attention_backend(channels: int, context: int) -> None:
    pytest.importorskip("triton")
    capability = torch.cuda.get_device_capability()
    if capability not in {(8, 9), (9, 0), (12, 0), (12, 1)}:
        pytest.skip("SageAttentionBackend does not support this GPU")
    query = torch.randn(
        2, 129, 8, channels, device="cuda", dtype=torch.float16
    )
    key = torch.randn(
        2, context, 2, channels, device="cuda", dtype=torch.float16
    )
    value = torch.randn_like(key)
    # Give each batch element and head its own magnitude, so that a mixed-up
    # scale changes the output, and keys a shared offset:
    query *= torch.linspace(0.25, 1, 16, device="cuda").view(2, 1, 8, 1)
    key *= key.new_tensor([0.5, 1, 0.25, 0.75]).view(2, 1, 2, 1)
    key += 4 * torch.randn_like(key[:, :1])
    value *= value.new_tensor([0.01, 1, 100, 0.1]).view(2, 1, 2, 1)
    entry = KVCacheEntry(key=key, value=value)
    quantized = Int8KeyFloat8Value().quantize(entry)
    quantized_key = cast(QuantizedTensor, quantized.key)
    quantized_value = cast(QuantizedTensor, quantized.value)
    options = {
        "attn_mask": None,
        "seqused_key_value": None,
        "is_causal": False,
        "dropout_p": 0.0,
        "scale": None,
    }
    backend = SageAttentionBackend()
    fp8 = Float8PerHead().quantize(entry)
    assert not backend.supports(query, key, value, **options)
    assert not backend.supports(query, fp8.key, fp8.value, **options)
    assert not backend.supports(
        query=query,
        key=quantized_key,
        value=quantized_value,
        attn_mask=None,
        seqused_key_value=None,
        is_causal=True,
        dropout_p=0.0,
        scale=None,
    )
    assert not backend.supports(
        query=query.detach().requires_grad_(),
        key=quantized_key,
        value=quantized_value,
        **options,
    )
    assert not backend.supports(
        query=query,
        key=replace(quantized_key, block_size=32),
        value=quantized_value,
        **options,
    )
    assert not backend.supports(
        query=query,
        key=quantized_key,
        value=replace(
            quantized_value, qdata=quantized_value.qdata.contiguous()
        ),
        **options,
    )
    supports = torch.compile(backend.supports, fullgraph=True)
    assert not supports(
        query=query,
        key=quantized_key,
        value=quantized_value,
        **options,
    )
    assert backend.supports(query, quantized_key, quantized_value, **options)
    assert not backend.use_query_scale

    # A key/value batch broadcast to the queries reads the same entries:
    broadcast = quantized._apply_tensor(lambda t: t[:1].expand_as(t))
    for key_value in (quantized, broadcast):
        quantized_key = cast(QuantizedTensor, key_value.key)
        quantized_value = cast(QuantizedTensor, key_value.value)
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
        error = (
            (out.float() - expected.float()).square().mean(dim=(1, 3)).sqrt()
        )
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
