# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from importlib import import_module
from typing import cast

import pytest
import torch
from torch import Tensor

from sdm._attention.backends import FP8AttentionBackend, TorchAttentionBackend
from sdm._attention.kv_cache import (
    Float8Tensor,
    Int8Tensor,
    KVCacheEntry,
    QuantizedTensor,
)
from sdm._attention.kv_cache_formats import Float8PerHead, Float8PerHeadPacked
from sdm.nn import SDPA
from sdm.testing import onlyCUDA, onlyFullTest


@onlyCUDA
@pytest.mark.usefixtures("compilation")
@onlyFullTest
@pytest.mark.parametrize(
    ("channels", "context"),
    [
        (32, 513),
        (32, 32_768),
        (64, 513),
        (128, 513),
        (128, 32_768),
        (256, 513),
    ],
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
