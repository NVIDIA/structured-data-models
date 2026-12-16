# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
from typing import cast

import pytest
import torch
from torch import Tensor

from sdm._attention.backends import SageAttentionBackend, TorchAttentionBackend
from sdm._attention.kv_cache import KVCacheEntry, QuantizedTensor
from sdm._attention.kv_cache_formats import Float8PerHead, Int8KeyFloat8Value
from sdm.nn import SDPA
from sdm.testing import onlyCUDA, onlyFullTest


@onlyCUDA
@pytest.mark.usefixtures("compilation")
@onlyFullTest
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
    assert backend.supports(query, key, value, **options)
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
            assert isinstance(out, Tensor)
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
            if channels == 32 and key_value is quantized:
                dynamic = torch.compile(sdpa, fullgraph=True)(
                    query, key, value
                )
                error = (
                    (dynamic.float() - out.float()).square().mean(dim=(1, 3))
                )
                norm = out.float().square().mean(dim=(1, 3))
                assert error.div(norm).sqrt().max() < 0.08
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
