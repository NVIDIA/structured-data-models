# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from typing import cast

from torch import Tensor

from sdm._attention.backends.base import AttentionBackend, _output_dtype
from sdm._attention.backends.quantized import _QuantizedAttentionBackend
from sdm._attention.kv_cache import (
    Float8Tensor,
    Int8Tensor,
    QuantizedTensor,
)
from sdm._attention.kv_cache_formats import Int8KeyFloat8Value
from sdm._kernels.sage_attention import _triton_sage_attention, sage_attention


@AttentionBackend.register("sage")
class SageAttentionBackend(_QuantizedAttentionBackend):
    r"""Attention backend with INT8 QK^T and FP8 (E4M3) PV from the
    `"SageAttention2++: A More Efficient Implementation of SageAttention2"
    <https://arxiv.org/abs/2505.21136>`_ paper.

    It reads keys and values quantized with ``Int8KeyFloat8Value`` and
    quantizes each query row with its own scale. It runs on GPUs with compute
    capability 8.9, 9.0, 12.0 or 12.1 and 32, 64, 128 or 256 channels per
    head, and declines masks, padding, causal attention, dropout and
    gradients.

    Args:
        plain_kv: How to handle unquantized keys and values. By default,
            quantize them for this call. Use ``"torch"`` to explicitly run
            PyTorch on plain inputs or ``"error"`` to require quantized inputs.
    """  # noqa: D205

    _input_format = Int8KeyFloat8Value()
    _available = _triton_sage_attention is not None

    def _forward_quantized(
        self,
        query: Tensor,
        key: QuantizedTensor,
        value: QuantizedTensor,
        *,
        scale: float | None,
        query_scale: Tensor | None,
    ) -> Tensor:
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
