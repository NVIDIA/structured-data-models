# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from abc import abstractmethod
from typing import Literal

import torch
from torch import Tensor

from sdm._attention.backends.base import AttentionBackend
from sdm._attention.backends.torch import TorchAttentionBackend
from sdm._attention.kv_cache import KVCacheEntry, QuantizedTensor
from sdm._attention.kv_cache_formats import KVCacheFormat

_TORCH = TorchAttentionBackend()
_DTYPES = {torch.float16, torch.bfloat16, torch.float32}


class _QuantizedAttentionBackend(AttentionBackend):
    """Run a quantized kernel with explicit handling of plain K/V."""

    _input_format: KVCacheFormat
    _available: bool

    def __init__(
        self, *, plain_kv: Literal["quantize", "torch", "error"] = "quantize"
    ) -> None:
        self.plain_kv = plain_kv
        self.kv_cache_format = self._input_format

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
        if isinstance(key, Tensor) and isinstance(value, Tensor):
            if self.plain_kv == "torch":
                return _TORCH.supports(
                    query=query,
                    key=key,
                    value=value,
                    attn_mask=attn_mask,
                    seqused_key_value=seqused_key_value,
                    is_causal=is_causal,
                    dropout_p=dropout_p,
                    scale=scale,
                    return_lse=return_lse,
                )
            if (
                self.plain_kv != "quantize"
                or key.dtype not in _DTYPES
                or value.dtype not in _DTYPES
            ):
                return False
            if torch.is_grad_enabled() and (
                key.requires_grad or value.requires_grad
            ):
                return False
        elif isinstance(key, QuantizedTensor) and isinstance(
            value, QuantizedTensor
        ):
            if not self._input_format.matches(key, value):
                return False
            if torch.is_grad_enabled() and (
                key.qdata.requires_grad
                or key.scale.requires_grad
                or value.qdata.requires_grad
                or value.scale.requires_grad
            ):
                return False
        else:
            return False
        return (
            self._available
            and query.dtype in _DTYPES
            and query.is_cuda
            and torch.cuda.get_device_capability(query.device)
            in {(8, 9), (9, 0), (12, 0), (12, 1)}
            and key.size(-1) == value.size(-1) == query.size(-1)
            and query.size(-1) in {32, 64, 128, 256}
            and attn_mask is None
            and seqused_key_value is None
            and not is_causal
            and dropout_p == 0.0
            and not return_lse
            and not (torch.is_grad_enabled() and query.requires_grad)
        )

    def forward(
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
        query_scale: Tensor | None,
        return_lse: bool,
    ) -> Tensor | tuple[Tensor, Tensor]:
        if isinstance(key, Tensor) and isinstance(value, Tensor):
            if self.plain_kv == "torch":
                return _TORCH.forward(
                    query=query,
                    key=key,
                    value=value,
                    attn_mask=attn_mask,
                    seqused_key_value=seqused_key_value,
                    is_causal=is_causal,
                    dropout_p=dropout_p,
                    scale=scale,
                    query_scale=query_scale,
                    return_lse=return_lse,
                )
            if self.plain_kv != "quantize":
                raise RuntimeError("Expected quantized keys and values")
            entry = self._input_format.quantize(
                KVCacheEntry(key=key, value=value)
            )
            key, value = entry.key, entry.value
        assert isinstance(key, QuantizedTensor)
        assert isinstance(value, QuantizedTensor)
        return self._forward_quantized(
            query=query,
            key=key,
            value=value,
            scale=scale,
            query_scale=query_scale,
        )

    @abstractmethod
    def _forward_quantized(
        self,
        query: Tensor,
        key: QuantizedTensor,
        value: QuantizedTensor,
        *,
        scale: float | None,
        query_scale: Tensor | None,
    ) -> Tensor: ...
