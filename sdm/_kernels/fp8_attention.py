# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Callable

import torch
from torch import Tensor

from sdm._attention.kv_cache import Float8Tensor

_triton_fp8_attention: Callable[..., Tensor] | None = None
try:
    from sdm._kernels.triton.attn_fwd__qk_e4m3__pv_e4m3__scale_head import (
        attn_fwd__qk_e4m3__pv_e4m3__scale_head as _triton_fp8_attention_impl,
    )
except ImportError:
    pass
else:
    _triton_fp8_attention = _triton_fp8_attention_impl


@torch.library.custom_op("sdm::fp8_attention", mutates_args=())
def fp8_attention(
    query: Tensor,  # [B, Q, Hq, C]
    query_scale: Tensor | None,  # [B, 1, Hq, 1]
    key: Tensor,  # [B, KV, Hkv, C]
    key_scale: Tensor,  # [B, 1, Hkv, 1]
    value: Tensor,  # [B, KV, Hkv, C]
    value_scale: Tensor,  # [B, 1, Hkv, 1]
    scale: float | None,
    dtype: torch.dtype,
) -> Tensor:  # [B, Hq, Q, C]
    """Quantize the queries and run the FP8 kernel as one operator, which
    `torch.compile` calls without tracing it.
    """
    assert _triton_fp8_attention is not None
    fp8_query = Float8Tensor.quantize(
        tensor=query,
        dim=(-3, -1),
        scale=query_scale,
    )

    # Launch settings measured to avoid register spills:
    channels, context = query.size(-1), key.size(-3)
    wide = channels == 256 or (channels == 128 and context >= 32_768)
    capability = torch.cuda.get_device_capability(query.device)
    blackwell = capability in {(12, 0), (12, 1)}
    blackwell_64 = channels == 64 and blackwell
    blackwell_256 = channels == 256 and blackwell

    v = value.permute(0, 2, 3, 1)  # [B, Hkv, C, KV]
    if context % 16 and (v.size(-1) == context or v.storage_offset() % 16):
        # Match the alignment of a packed FP8 cache.
        padded = v.new_empty(*v.shape[:-1], context + 16 - context % 16)
        padded[..., context:].zero_()
        padded[..., :context].copy_(v[..., :context])
        v = padded

    return _triton_fp8_attention(
        q=fp8_query.qdata.transpose(1, 2).contiguous(),  # [B, Hq, Q, C]
        k=key.transpose(1, 2).contiguous(),  # [B, Hkv, KV, C]
        v=v.contiguous(),  # [B, Hkv, C, KV']
        qs=fp8_query.scale.transpose(1, 2).contiguous(),  # [B, Hq, 1, 1]
        ks=key_scale.transpose(1, 2).contiguous(),  # [B, Hkv, 1, 1]
        vs=value_scale.transpose(1, 2).contiguous(),  # [B, Hkv, 1, 1]
        dtype=dtype,
        query_tile=32 if blackwell_256 else 64 if channels == 256 else 128,
        scale=scale,
        context_tile=64 if wide or blackwell_64 or context < 32_768 else 128,
        warps=8 if wide and not blackwell_256 else 4,
        stages=4 if blackwell_64 else 3 if blackwell_256 else 2,
        accumulation_chunk=0 if blackwell_64 else 16,
        scale_weights_in_exp=blackwell_64,
        fuse_score_scale=blackwell_64,
    )


@fp8_attention.register_fake
def _fp8_attention_fake(
    query: Tensor,
    query_scale: Tensor | None,
    key: Tensor,
    key_scale: Tensor,
    value: Tensor,
    value_scale: Tensor,
    scale: float | None,
    dtype: torch.dtype,
) -> Tensor:
    return query.new_empty(query.transpose(1, 2).size(), dtype=dtype)
