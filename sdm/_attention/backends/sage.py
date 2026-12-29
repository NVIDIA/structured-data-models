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
    Int8Tensor,
    KVCacheEntry,
    QuantizedTensor,
)
from sdm._attention.kv_cache_formats import Int8KeyFloat8Value
from sdm._kernels.sage_attention import _triton_sage_attention, sage_attention


@AttentionBackend.register("sage")
class SageAttentionBackend(AttentionBackend):
    r"""Attention backend with INT8 QK^T and FP8 (E4M3) PV from the
    `"SageAttention2++: A More Efficient Implementation of SageAttention2"
    <https://arxiv.org/abs/2505.21136>`_ paper.

    It reads keys and values quantized with ``Int8KeyFloat8Value`` and
    quantizes each query row with its own scale. It runs on GPUs with compute
    capability 8.9, 9.0, 12.0 or 12.1 and 32, 64, 128 or 256 channels per
    head, and declines masks, padding, causal attention, dropout and
    gradients.
    """  # noqa: D205

    kv_cache_format = Int8KeyFloat8Value()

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
            and _triton_sage_attention is not None
            and _supports_quantized(
                query,
                key,
                value,
                kv_cache_format=SageAttentionBackend.kv_cache_format,
                attn_mask=attn_mask,
                seqused_key_value=seqused_key_value,
                is_causal=is_causal,
                dropout_p=dropout_p,
            )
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
        if isinstance(key, Tensor) and isinstance(value, Tensor):
            entry = SageAttentionBackend.kv_cache_format.quantize(
                KVCacheEntry(key=key, value=value)
            )
            key, value = entry.key, entry.value
        key, value = cast(Int8Tensor, key), cast(Float8Tensor, value)
        out = sage_attention(
            q=query.transpose(1, 2),  # [B, Hq, Q, C]
            k=key.qdata.transpose(1, 2),  # [B, Hkv, KV, C]
            v=value.qdata.permute(0, 2, 3, 1),  # [B, Hkv, C, KV]
            ks=key.scale[..., 0].transpose(1, 2),  # [B, Hkv, KV / 64]
            vs=value.scale[:, 0],  # [B, Hkv, C]
            dtype=_output_dtype(query),
            scale=scale,
            context_tile=key.block_size,
        )  # [B, Hq, Q, C]
        return out.transpose(1, 2)
