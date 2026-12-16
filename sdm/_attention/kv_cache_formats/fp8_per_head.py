# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: D205

from typing import cast

import torch
from torch import Tensor

from sdm._attention.kv_cache import Float8Tensor, KVCacheEntry, QuantizedTensor
from sdm._attention.kv_cache_formats.base import KVCacheFormat


@KVCacheFormat.register("fp8_per_head")
class Float8PerHead(KVCacheFormat):
    r"""Per-head FP8 (E4M3) key/value cache format with keys smoothed as in the
    `"SageAttention: Accurate 8-Bit Attention for Plug-and-play Inference
    Acceleration" <https://arxiv.org/abs/2410.02367>`_ paper.

    Each head has one FP32 scale. Keys are smoothed by subtracting their mean
    over rows per head and channel before quantization.
    This leaves attention unchanged, since softmax is invariant to a shift
    shared by all keys of a query, and spends FP8's range on the differences
    between keys.
    """

    def matches(self, key: QuantizedTensor, value: QuantizedTensor) -> bool:
        return (
            isinstance(key, Float8Tensor)
            and isinstance(value, Float8Tensor)
            and key.scale.size() == (*key.size()[:-3], 1, key.size(-2), 1)
            and value.scale.size()
            == (*value.size()[:-3], 1, value.size(-2), 1)
        )

    def quantize(self, entry: KVCacheEntry) -> KVCacheEntry:
        key, value = cast(Tensor, entry.key), cast(Tensor, entry.value)
        mean = key.mean(dim=-3, keepdim=True, dtype=torch.float32)
        key = Float8Tensor.quantize(key - mean.to(key.dtype), dim=(-3, -1))
        value = Float8Tensor.quantize(value, dim=(-3, -1))  # [..., 1, H, 1]
        entry = entry._replace(key=key, value=value)
        return entry._apply_tensor(lambda tensor: tensor.contiguous())
