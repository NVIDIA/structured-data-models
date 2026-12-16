# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from typing import ClassVar, cast

import torch
from torch import Tensor

from sdm._attention.kv_cache import (
    Float8Tensor,
    Int8Tensor,
    KVCacheEntry,
    QuantizedTensor,
)
from sdm._attention.kv_cache_formats.base import KVCacheFormat


@KVCacheFormat.register("int8_key_fp8_value")
class Int8KeyFloat8Value(KVCacheFormat):
    """Quantizes keys to INT8 and values to FP8 (E4M3).

    Keys share one FP32 scale per head and block of 64 keys, and values one
    per head and channel that maps them to at most 2.25 in magnitude.
    Dequantized keys lack their mean over rows per head and channel, which
    softmax attention ignores.
    """

    block_size: ClassVar[int] = 64

    def matches(self, key: QuantizedTensor, value: QuantizedTensor) -> bool:
        return (
            isinstance(key, Int8Tensor)
            and isinstance(value, Float8Tensor)
            and key.block_size == self.block_size
            and key.scale.size()
            == (
                *key.size()[:-3],
                -(-key.size(-3) // key.block_size),
                key.size(-2),
                1,
            )
            and value.scale.size()
            == (*value.size()[:-3], 1, *value.size()[-2:])
            and value.qdata.stride(-3) == 1
        )

    def quantize(self, entry: KVCacheEntry) -> KVCacheEntry:
        key, value = cast(Tensor, entry.key), cast(Tensor, entry.value)
        value = value.detach()
        key = (
            key.detach()
            .transpose(-3, -2)
            .clone(memory_format=torch.contiguous_format)
        )  # [..., H, KV, C]
        key -= key.mean(dim=-2, keepdim=True, dtype=torch.float32).to(key)
        n, padding = key.size(-2), -key.size(-2) % self.block_size
        amax = key.new_zeros(*key.size()[:-2], n + padding, dtype=torch.float)
        amax[..., :n] = key.abs().amax(dim=-1)  # [..., H, KV']
        scale = amax.unflatten(-1, (-1, self.block_size)).amax(dim=-1)
        scale = scale.div_(127).clamp_min_(1e-12)  # [..., H, KV' / 64]
        rows = scale.repeat_interleave(self.block_size, dim=-1)[..., :n]
        qkey = key.div_(rows[..., None]).round_().to(torch.int8)

        # Attention sums 64 weighted values in FP16, finite for values <= 2.25:
        fp8_value = Float8Tensor.quantize(
            value,
            dim=-3,
            scale=value.abs().amax(dim=-3, keepdim=True) / 2.25,
        )
        qvalue = fp8_value.qdata.new_zeros(
            *value.size()[:-3], *value.size()[-2:], n + padding
        )  # [..., H, C, KV']
        qvalue[..., :n] = fp8_value.qdata.movedim(-3, -1)

        return entry._replace(
            key=Int8Tensor(
                qdata=qkey.transpose(-3, -2),  # [..., KV, H, C]
                scale=scale.transpose(-2, -1)[..., None],
                block_size=self.block_size,
            ),
            value=Float8Tensor(
                qdata=qvalue[..., :n].movedim(-1, -3),  # [..., KV, H, C]
                scale=fp8_value.scale,  # [..., 1, H, C]
            ),
        )
