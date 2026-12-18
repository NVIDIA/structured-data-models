# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from typing import cast

from torch import Tensor

from sdm._attention.backends.base import (
    AttentionBackend,
    _output_dtype,
    _supports_quantized,
)
from sdm._attention.kv_cache import (
    Float8Tensor,
    QuantizedTensor,
    _PackedFloat8Value,
)
from sdm._attention.kv_cache_formats import Float8PerHead
from sdm._kernels.fp8_attention import _triton_fp8_attention, fp8_attention


@AttentionBackend.register("fp8")
class FP8AttentionBackend(AttentionBackend):
    r"""Attention backend with FP8 (E4M3) matrix multiplications.

    It reads keys and values quantized with ``Float8PerHead``. It runs on
    GPUs with compute capability 8.9, 9.0, 12.0 or 12.1 and 32, 64, 128 or
    256 channels per head, and on compute capability 10.7 with 64 channels
    per head. It declines masks, padding, causal attention, dropout and
    gradients.
    """

    kv_cache_format = Float8PerHead()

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
            not return_lse
            and _triton_fp8_attention is not None
            and isinstance(key, Float8Tensor)
            and isinstance(value, Float8Tensor)
            and key.size()[-3:] == value.size()[-3:]
            and _supports_quantized(
                query,
                key,
                value,
                attn_mask=attn_mask,
                seqused_key_value=seqused_key_value,
                is_causal=is_causal,
                dropout_p=dropout_p,
                allow_rubin=query.size(-1) == 64,
            )
            and key.scale.size() == (*key.size()[:-3], 1, key.size(-2), 1)
            and value.scale.size()
            == (*value.size()[:-3], 1, value.size(-2), 1)
            and query.size(-1) in {32, 64, 128, 256}
        )

    def forward(
        self,
        query: Tensor,  # [B, Q, Hq, C]
        key: Tensor | QuantizedTensor,  # [B, KV, Hkv, C]
        value: Tensor | QuantizedTensor,  # [B, KV, Hkv, C]
        *,
        attn_mask: Tensor | None,
        seqused_key_value: Tensor | None,
        is_causal: bool,
        dropout_p: float,
        scale: float | None,
        query_scale: Tensor | None,
        return_lse: bool,
    ) -> Tensor:  # [B, Q, Hq, C]
        key, value = cast(Float8Tensor, key), cast(Float8Tensor, value)
        out = fp8_attention(
            query=query,
            query_scale=query_scale if self.use_query_scale else None,
            key=key.qdata,
            key_scale=key.scale,
            value=(
                value.padded_qdata
                if isinstance(value, _PackedFloat8Value)
                else value.qdata
            ),
            value_scale=value.scale,
            scale=scale,
            dtype=_output_dtype(query),
        )  # [B, Hq, Q, C]
        return out.transpose(1, 2)
