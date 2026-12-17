# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from typing import cast

from torch import Tensor

from sdm._attention.backends.base import AttentionBackend
from sdm._attention.kv_cache import QuantizedTensor
from sdm._kernels.flash_attention import flash_attention


@AttentionBackend.register("fa3")
class FlashAttention3Backend(AttentionBackend):
    r"""Attention backend using FlashAttention-3 on Hopper GPUs.

    It requires FP16/BF16 inputs and declines general masks, causal
    attention, and attention dropout.
    """

    def supports(
        self,
        query: Tensor,
        key: Tensor | QuantizedTensor,
        value: Tensor | QuantizedTensor,
        *,
        attn_mask: Tensor | None,
        seqused_key_value: Tensor | None,
        is_causal: bool,
        dropout_p: float,
        scale: float | None,
        return_lse: bool,
    ) -> bool:
        return (
            isinstance(key, Tensor)
            and isinstance(value, Tensor)
            and attn_mask is None
            and not is_causal
            and dropout_p == 0.0
            and not return_lse
        )

    def forward(
        self,
        query: Tensor,  # [B, Q, Hq, C]
        key: Tensor | QuantizedTensor,  # [B, KV, Hkv, C]
        value: Tensor | QuantizedTensor,  # [B, KV, Hkv, C]
        *,
        attn_mask: Tensor | None,
        seqused_key_value: Tensor | None,  # [B]
        is_causal: bool,
        dropout_p: float,
        scale: float | None,
        query_scale: Tensor | None,
        return_lse: bool,
    ) -> Tensor:  # [B, Q, Hq, C]
        return flash_attention(
            query=query,
            key=cast(Tensor, key),
            value=cast(Tensor, value),
            lengths=seqused_key_value,
            scale=scale,
        )
