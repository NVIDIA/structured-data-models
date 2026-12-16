# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from sdm._attention.kv_cache import (
    Float8Tensor,
    Int8Tensor,
    KVCacheEntry,
    QuantizedTensor,
)
from sdm._attention.kv_cache_formats import Float8PerHead
from sdm.cache import Cache


def test_kv_cache_entry_scales() -> None:
    x = torch.ones(2, 3, 1, 4)  # [B, KV, H, C]
    entry = Float8PerHead().quantize(KVCacheEntry(key=x, value=x))
    assert Cache(entry=entry).size() == 2 * 24 * 1 + 2 * 2 * 4

    entry = entry._replace(query_scale=torch.ones(2, 1, 1, 1))
    assert Cache(entry=entry).size() == 2 * 24 * 1 + 3 * 2 * 4
    query_scale = entry.to("meta").query_scale
    assert query_scale is not None
    assert query_scale.is_meta


def test_float8_tensor_quantize_with_scale() -> None:
    x = torch.tensor([1.0, -2.0, 1000.0])
    quantized = Float8Tensor.quantize(x, dim=-1, scale=torch.tensor([0.5]))
    torch.testing.assert_close(
        actual=quantized.dequantize(torch.float32),
        expected=torch.tensor([1.0, -2.0, 224.0]),
    )


def test_float8_tensor_scale_products_stay_normal() -> None:
    x = torch.zeros(1, 4, 2, 8, dtype=torch.bfloat16)
    scale = Float8Tensor.quantize(x, dim=(-3, -1)).scale
    assert (scale * scale).min() >= torch.finfo(torch.float32).tiny


@pytest.mark.parametrize("block_size", [1, 64, 100])
def test_int8_tensor(block_size: int) -> None:
    qdata = torch.randint(-127, 128, (2, 100, 3, 4), dtype=torch.int8)
    blocks = -(-100 // block_size)
    scale = torch.rand(2, blocks, 3, 1)  # [B, ceil(R / block_size), H, 1]
    quantized = Int8Tensor(qdata=qdata, scale=scale, block_size=block_size)
    # The scale of each row, from the index of its block:
    row_scale = scale[:, torch.arange(100) // block_size]
    assert isinstance(quantized, QuantizedTensor)

    torch.testing.assert_close(
        actual=quantized.dequantize(torch.float32),
        expected=qdata * row_scale,
    )
    assert quantized.to("meta").block_size == block_size
