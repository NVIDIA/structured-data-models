# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
from importlib import import_module
from typing import cast

import pytest
import torch
import torch.nn.functional as F
from torch import Tensor

from sdm.cache import (
    Float8PerHead,
    Float8PerHeadPacked,
    Float8Tensor,
    Int8KeyFloat8Value,
    Int8Tensor,
    KVCacheEntry,
    QuantizedTensor,
)
from sdm.nn import SDPA
from sdm.nn.attention_backend import (
    AttentionBackend,
    FlashAttention3Backend,
    FP8AttentionBackend,
    FP8QueryScaleAttentionBackend,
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
        "return_lse": False,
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
    fp8_sdpa = SDPA(num_query_heads=4, attention_backend="fp8_query_scale")

    assert sdpa(query, key, value).eq(0).all()
    with pytest.raises(RuntimeError, match="FlashAttention3Backend does not"):
        fa3(query, key, value, is_causal=True)
    with pytest.raises(
        RuntimeError, match="FP8QueryScaleAttentionBackend does not"
    ):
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


@pytest.mark.parametrize(
    "backend",
    [
        FlashAttention3Backend(),
        FP8AttentionBackend(),
        FP8QueryScaleAttentionBackend(),
        SageAttentionBackend(),
    ],
)
def test_attention_backend_declines_lse(backend: AttentionBackend) -> None:
    query = torch.randn(2, 5, 4, 8)
    key = torch.randn(2, 3, 4, 8)
    assert not backend.supports(
        query=query,
        key=key,
        value=key,
        attn_mask=None,
        seqused_key_value=None,
        is_causal=False,
        dropout_p=0.0,
        scale=None,
        return_lse=True,
    )


def test_attention_backend_list_registry() -> None:
    names = AttentionBackend.list_registry()
    assert {"torch", "fa3", "fp8", "fp8_query_scale", "sage"} <= set(names)
    assert "fp8_dynamic" not in names
    dynamic = AttentionBackend.from_registry("fp8")
    calibrated = AttentionBackend.from_registry("fp8_query_scale")
    assert type(dynamic) is FP8AttentionBackend
    assert type(calibrated) is FP8QueryScaleAttentionBackend
    assert not dynamic.use_query_scale
    assert calibrated.use_query_scale


@onlyCUDA
@pytest.mark.usefixtures("compilation")
@pytest.mark.parametrize(
    ("channels", "context"),
    [(32, 513), (32, 32768), (64, 513), (128, 513), (128, 32768), (256, 513)],
)
def test_fp8_attention_backend(channels: int, context: int) -> None:
    pytest.importorskip("triton")
    capability = torch.cuda.get_device_capability()
    if capability not in {(8, 9), (9, 0), (12, 0), (12, 1)} and (
        capability != (10, 7) or channels != 64
    ):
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
        "return_lse": False,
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
        expected = cast(
            Tensor,
            TorchAttentionBackend().forward(
                query=query,
                key=quantized_key.dequantize(query.dtype),
                value=quantized_value.dequantize(query.dtype),
                query_scale=None,
                **options,
            ),
        )
        sdpa = SDPA(
            num_query_heads=query.size(-2),
            num_key_value_heads=quantized_key.size(-2),
            attention_backend=backend,
        )
        compiled = torch.compile(sdpa, fullgraph=True)(
            query, quantized_key, quantized_value
        )

    assert torch.equal(compiled, out)
    assert out.dtype == expected.dtype
    # Relative errors per batch element and head:
    error = (out.float() - expected.float()).square().mean(dim=(1, 3)).sqrt()
    norm = expected.float().square().mean(dim=(1, 3)).sqrt()
    assert error.div(norm).max() < 0.08


@onlyCUDA
@pytest.mark.usefixtures("compilation")
@pytest.mark.parametrize(
    ("channels", "context"),
    [(32, 513), (64, 8193), (64, 512), (128, 40), (256, 513)],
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
        "return_lse": False,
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
        return_lse=False,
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
            expected = cast(
                Tensor,
                TorchAttentionBackend().forward(
                    query=query,
                    key=quantized_key.dequantize(query.dtype),
                    value=quantized_value.dequantize(query.dtype),
                    query_scale=None,
                    **options,
                ),
            )
            sdpa = SDPA(
                num_query_heads=query.size(-2),
                num_key_value_heads=quantized_key.size(-2),
                attention_backend=backend,
            )
            compiled = torch.compile(sdpa, fullgraph=True)(
                query, quantized_key, quantized_value
            )

        assert torch.equal(compiled, out)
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


@onlyCUDA
@pytest.mark.usefixtures("compilation")
@pytest.mark.parametrize(
    ("batch", "context"), [(2, 513), (1, 8193), (1, 8192)]
)
def test_fp8_attention_backend_packed_cache(
    batch: int, context: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("triton")
    if torch.cuda.get_device_capability() not in {
        (8, 9),
        (9, 0),
        (10, 7),
        (12, 0),
        (12, 1),
    }:
        pytest.skip("FP8AttentionBackend does not support this GPU")
    query = torch.randn(batch, 129, 8, 64, device="cuda", dtype=torch.bfloat16)
    key = torch.randn(batch, context, 2, 64, device="cuda", dtype=query.dtype)
    entry = KVCacheEntry(key=key, value=torch.randn_like(key))
    normal = Float8PerHead().quantize(entry)
    packed = Float8PerHeadPacked().quantize(entry)
    module = SDPA(
        num_query_heads=8, num_key_value_heads=2, attention_backend="fp8"
    )
    assert isinstance(packed.key, Float8Tensor)
    assert isinstance(packed.value, Float8Tensor)
    shorter = Float8Tensor(
        qdata=packed.value.qdata[..., :-1, :, :], scale=packed.value.scale
    )
    assert not FP8AttentionBackend().supports(
        query,
        packed.key,
        shorter,
        attn_mask=None,
        seqused_key_value=None,
        is_causal=False,
        dropout_p=0.0,
        scale=None,
        return_lse=False,
    )
    op = import_module("sdm._kernels.fp8_attention")
    original = op._triton_fp8_attention
    assert original is not None
    launches = []

    def observe(**kwargs: Tensor) -> Tensor:
        launches.append((kwargs["k"].data_ptr(), kwargs["v"].data_ptr()))
        return original(**kwargs)

    with torch.inference_mode():
        expected = module(query, normal.key, normal.value)
        with monkeypatch.context() as patch:
            patch.setattr(op, "_triton_fp8_attention", observe)
            assert torch.equal(
                expected, module(query, packed.key, packed.value)
            )
        assert launches == [
            (packed.key.qdata.data_ptr(), packed.value.qdata.data_ptr())
        ]
        compiled = torch.compile(module, fullgraph=True)
        assert torch.equal(expected, compiled(query, packed.key, packed.value))
        copied = packed._apply_tensor(lambda t: t.contiguous())
        assert torch.equal(expected, module(query, copied.key, copied.value))
