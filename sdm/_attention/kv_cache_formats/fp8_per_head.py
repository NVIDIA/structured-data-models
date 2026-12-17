# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: D205

from dataclasses import replace
from typing import cast

import torch
from torch import Tensor

from sdm._attention.kv_cache import (
    Float8Tensor,
    KVCacheEntry,
    _PackedFloat8Value,
)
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

    def quantize(self, entry: KVCacheEntry) -> KVCacheEntry:
        key, value = cast(Tensor, entry.key), cast(Tensor, entry.value)
        mean = key.mean(dim=-3, keepdim=True, dtype=torch.float32)
        key = Float8Tensor.quantize(key - mean.to(key.dtype), dim=(-3, -1))
        value = Float8Tensor.quantize(value, dim=(-3, -1))  # [..., 1, H, 1]
        entry = entry._replace(key=key, value=value)
        return entry._apply_tensor(lambda tensor: tensor.contiguous())


@KVCacheFormat.register("fp8_per_head_packed")
class Float8PerHeadPacked(Float8PerHead):
    r"""Stores per-head FP8 projections in the fused attention layout."""

    def quantize(self, entry: KVCacheEntry) -> KVCacheEntry:
        entry = super().quantize(entry)
        key = cast(Float8Tensor, entry.key)
        value = cast(Float8Tensor, entry.value)
        qkey = key.qdata.transpose(-3, -2).contiguous().transpose(-3, -2)
        qvalue = value.qdata.movedim(-3, -1)
        rows = qvalue.size(-1)
        # Keep the logical view strided for both aligned and unaligned row
        # counts. A single compiled graph can then handle both cases.
        padding = 16 - rows % 16
        padded = qvalue.new_empty(*qvalue.shape[:-1], rows + padding)
        padded[..., :rows].copy_(qvalue)
        padded[..., rows:].zero_()
        padded_values = padded.movedim(-1, -3)
        return entry._replace(
            key=replace(key, qdata=qkey),
            value=_PackedFloat8Value(
                qdata=padded_values[..., :rows, :, :],
                scale=value.scale,
                padded_qdata=padded_values,
            ),
        )
