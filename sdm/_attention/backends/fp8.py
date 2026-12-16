# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from typing import cast

from torch import Tensor

from sdm._attention.backends.base import AttentionBackend, _output_dtype
from sdm._attention.backends.quantized import _QuantizedAttentionBackend
from sdm._attention.kv_cache import Float8Tensor, QuantizedTensor
from sdm._attention.kv_cache_formats import Float8PerHead
from sdm._kernels.fp8_attention import _triton_fp8_attention, fp8_attention


@AttentionBackend.register("fp8")
class FP8AttentionBackend(_QuantizedAttentionBackend):
    r"""Attention backend with FP8 (E4M3) matrix multiplications.

    It reads keys and values quantized with ``Float8PerHead``. It runs on
    GPUs with compute capability 8.9, 9.0, 12.0 or 12.1 and 32, 64, 128 or
    256 channels per head, and declines masks, padding, causal attention,
    dropout and gradients.

    Args:
        plain_kv: How to handle unquantized keys and values. By default,
            quantize them for this call. Use ``"torch"`` to explicitly run
            PyTorch on plain inputs or ``"error"`` to require quantized inputs.
    """

    _input_format = Float8PerHead()
    _available = _triton_fp8_attention is not None

    def _forward_quantized(
        self,
        query: Tensor,
        key: QuantizedTensor,
        value: QuantizedTensor,
        *,
        scale: float | None,
        query_scale: Tensor | None,
    ) -> Tensor:
        key, value = cast(Float8Tensor, key), cast(Float8Tensor, value)
        out = fp8_attention(
            query=query,
            query_scale=query_scale if self.use_query_scale else None,
            key=key.qdata,
            key_scale=key.scale,
            value=value.qdata,
            value_scale=value.scale,
            scale=scale,
            dtype=_output_dtype(query),
        )  # [B, Hq, Q, C]
        return out.transpose(1, 2)
