# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import math
from typing import cast

import pytest
import torch
from torch import Tensor

from sdm.cache import Int8KeyFloat8Value, KVCacheEntry, QuantizedTensor

pytest.importorskip("triton")
from sdm._kernels.triton.attn_fwd__qk_i8__pv_e4m3__scale_block import (
    attn_fwd__qk_i8__pv_e4m3__scale_block,
)

pytestmark = [
    pytest.mark.cuda,
    pytest.mark.skipif(
        not torch.cuda.is_available()
        or torch.cuda.get_device_capability() < (8, 9),
        reason="FP8 attention requires an Ada or newer CUDA GPU",
    ),
]


def attention(q: Tensor, k: Tensor, v: Tensor) -> Tensor:
    entry = Int8KeyFloat8Value().quantize(
        KVCacheEntry(key=k.transpose(1, 2), value=v.transpose(1, 2))
    )
    key = cast(QuantizedTensor, entry.key)
    value = cast(QuantizedTensor, entry.value)
    return attn_fwd__qk_i8__pv_e4m3__scale_block(
        q=q,
        k=key.qdata.transpose(1, 2),
        v=value.qdata.permute(0, 2, 3, 1),
        ks=key.scale[..., 0].transpose(1, 2).contiguous(),
        vs=value.scale[:, 0],
        dtype=q.dtype,
    )


def relative_rms(actual: Tensor, expected: Tensor) -> float:
    error = (actual.float() - expected.float()).square().mean().sqrt()
    return (error / expected.float().square().mean().sqrt()).item()


@pytest.mark.parametrize(
    ("batch", "kv_heads", "queries", "context"),
    [
        (2, 8, 129, 513),
        (1, 8, 16, 8193),
        (1, 8, 1000, 4097),
        (2, 2, 129, 513),
        (2, 8, 129, 40),
        (10_000, 8, 2, 3),
    ],
)
def test_gaussian(
    batch: int, kv_heads: int, queries: int, context: int
) -> None:
    with torch.inference_mode():
        q = torch.randn(
            batch, 8, queries, 64, device="cuda", dtype=torch.float16
        )
        k = torch.randn(
            batch, kv_heads, context, 64, device="cuda", dtype=torch.float16
        )
        v = torch.randn_like(k)
        actual = attention(q=q, k=k, v=v)
        expected = torch.nn.functional.scaled_dot_product_attention(
            q.float(), k.float(), v.float(), enable_gqa=True
        )
        assert actual.isfinite().all()
        assert relative_rms(actual, expected) < 0.05


def test_keys_with_shared_offset() -> None:
    # 99% of each key's norm is a vector shared by all keys, and queries are
    # scaled up, so scores are large but differ little between keys.
    with torch.inference_mode():
        context = 8192
        offset = torch.randn(1, 4, 1, 64, device="cuda")
        offset *= 0.99 * 8 / offset.norm(dim=-1, keepdim=True)
        k = offset + 0.14 * torch.randn(1, 4, context, 64, device="cuda")
        q = torch.randn(1, 4, 256, 64, device="cuda")
        q *= (
            10.6 * math.log(context) / q.square().mean(-1, keepdim=True).sqrt()
        )
        v = torch.randn_like(k)
        actual = attention(q=q.half(), k=k.half(), v=v.half())
        expected = torch.nn.functional.scaled_dot_product_attention(q, k, v)
        assert relative_rms(actual, expected) < 0.1


def test_long_context_accumulation() -> None:
    # Uniform attention over many values with a shared offset sums large
    # weighted values; each one must still count.
    with torch.inference_mode():
        q = torch.zeros(1, 1, 128, 64, device="cuda", dtype=torch.float16)
        k = torch.randn(1, 1, 32768, 64, device="cuda", dtype=torch.float16)
        v = 1 + 0.1 * torch.randn_like(k)
        actual = attention(q=q, k=k, v=v)
        expected = v.float().mean(dim=-2, keepdim=True).expand_as(actual)
        assert relative_rms(actual, expected) < 0.01
