# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0


from typing import cast

import torch
from torch import Tensor

from sdm._attention.backends.base import AttentionBackend
from sdm._attention.backends.torch import TorchAttentionBackend
from sdm._attention.kv_cache import QuantizedTensor
from sdm._kernels.cudnn_attention import (
    cudnn_varlen_sdpa,
    supports_cudnn_padding,
)


@AttentionBackend.register("cudnn")
class CuDNNAttentionBackend(TorchAttentionBackend):
    r"""cuDNN padding attention for FP16/BF16 CUDA inference.

    Uses the optional cuDNN frontend when the call supplies key/value
    lengths and an execution plan is available. Other calls use Torch.
    Each native shape has a cached plan. Warm the shape before CUDA graph
    capture to record the native path.
    """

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
        key, value = cast(Tensor, key), cast(Tensor, value)
        if (
            seqused_key_value is not None
            and attn_mask is None
            and not is_causal
            and not return_lse
            and dropout_p == 0.0
            and scale is None
            and not torch.is_grad_enabled()
            and supports_cudnn_padding(query, key, value, seqused_key_value)
            and (
                not torch.is_autocast_enabled(query.device.type)
                or query.dtype == torch.get_autocast_dtype(query.device.type)
            )
        ):
            return cudnn_varlen_sdpa(query, key, value, seqused_key_value)
        return super().forward(
            query,
            key,
            value,
            attn_mask=attn_mask,
            seqused_key_value=seqused_key_value,
            is_causal=is_causal,
            dropout_p=dropout_p,
            scale=scale,
            query_scale=query_scale,
            return_lse=return_lse,
        )
