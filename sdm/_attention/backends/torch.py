# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import torch
from torch import Tensor

from sdm._attention.backends.base import AttentionBackend, _output_dtype
from sdm._attention.kv_cache import QuantizedTensor
from sdm._attention.kv_cache_formats import KVCacheFormat
from sdm._kernels.sdpa import sdpa

_MAX_BATCH_SIZE = 65_535


@AttentionBackend.register("torch")
class TorchAttentionBackend(AttentionBackend):
    r"""Attention backend using PyTorch's scaled dot-product attention.

    Args:
        kv_cache_format: Optional storage format for fitted keys and values.
            With a quantized format, both fit and predict dequantize the
            stored projections before running PyTorch attention.
    """

    def __init__(
        self, *, kv_cache_format: KVCacheFormat | None = None
    ) -> None:
        if kv_cache_format is not None:
            self.kv_cache_format = kv_cache_format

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
        if not isinstance(key, Tensor) or not isinstance(value, Tensor):
            return (
                not return_lse
                and self.kv_cache_format is not None
                and isinstance(key, QuantizedTensor)
                and isinstance(value, QuantizedTensor)
                and self.kv_cache_format.matches(key, value)
            )
        if not return_lse:
            return True
        return (
            attn_mask is None
            and seqused_key_value is None
            and not is_causal
            and dropout_p == 0.0
            and not (
                torch.is_grad_enabled()
                and (
                    query.requires_grad
                    or key.requires_grad
                    or value.requires_grad
                )
            )
            and (not query.is_cuda or _supports_efficient(query, key, value))
        )

    def forward(
        self,
        query: Tensor,  # [B, Q, Hq, C]
        key: Tensor | QuantizedTensor,  # [B, KV, Hkv, C]
        value: Tensor | QuantizedTensor,  # [B, KV, Hkv, Cv]
        *,
        attn_mask: Tensor | None,  # [B, Hq, Q, KV]
        seqused_key_value: Tensor | None,  # [B]
        is_causal: bool,
        dropout_p: float,
        scale: float | None,
        query_scale: Tensor | None,
        return_lse: bool,
    ) -> Tensor | tuple[Tensor, Tensor]:  # [B, Q, Hq, Cv], [B, Q, Hq]
        if isinstance(key, QuantizedTensor):
            key = key.dequantize(_output_dtype(query))
        if isinstance(value, QuantizedTensor):
            value = value.dequantize(_output_dtype(query))
        if return_lse and query.is_cuda:
            return _efficient_attention(query, key, value, scale=scale)
        if return_lse:
            return _math_attention(query, key, value, scale=scale)

        if (  # Softmax over a single key is one, so skip SDPA.
            key.size(-3) == 1
            and (attn_mask is None or attn_mask.dtype == torch.bool)
            and seqused_key_value is None
            and not torch.is_grad_enabled()
            and dropout_p == 0.0
        ):
            if query.size(-2) != value.size(-2):
                value = value.repeat_interleave(
                    query.size(-2) // value.size(-2), dim=-2
                )
            out = value.expand(*query.size()[:-1], value.size(-1))
            if attn_mask is not None:
                out = out.masked_fill(~attn_mask.transpose(-3, -2), 0.0)
            return out

        if seqused_key_value is not None:
            key_index = torch.arange(key.size(-3), device=key.device)
            attn_mask = key_index < seqused_key_value[:, None]  # [B, KV]
            attn_mask = attn_mask[:, None, None, :].expand(
                -1, -1, query.size(-3), -1
            )  # [B, 1, Q, KV]

        enable_gqa = False
        if query.size(-2) != key.size(-2):
            enable_gqa = True

        return sdpa(
            query=query.transpose(-3, -2),  # [B, Hq, Q, C]
            key=key.transpose(-3, -2),  # [B, Hkv, KV, C]
            value=value.transpose(-3, -2),  # [B, Hkv, KV, Cv]
            attn_mask=attn_mask,
            dropout_p=dropout_p,
            enable_gqa=enable_gqa,
            is_causal=is_causal,
            scale=scale,
        )


def _supports_efficient(query: Tensor, key: Tensor, value: Tensor) -> bool:
    dtype = _output_dtype(query)
    batch_size = min(query.size(0), _MAX_BATCH_SIZE)
    q, k, v = (
        tensor.new_empty(tensor.size(-1), dtype=dtype).expand(
            batch_size, query.size(-2), tensor.size(-3), tensor.size(-1)
        )
        for tensor in (query, key, value)
    )  # [B, Hq, S, C]
    params = torch.backends.cuda.SDPAParams(
        q,
        k,
        v,
        None,  # attn_mask
        0.0,  # dropout_p
        False,  # is_causal
        False,  # enable_gqa
    )
    return torch.backends.cuda.can_use_efficient_attention(params)


def _efficient_attention(
    query: Tensor,  # [B, Q, Hq, C]
    key: Tensor,  # [B, KV, Hkv, C]
    value: Tensor,  # [B, KV, Hkv, Cv]
    scale: float | None,
) -> tuple[Tensor, Tensor]:  # [B, Q, Hq, Cv], [B, Q, Hq]
    # Autocast does not apply to private operators:
    dtype = _output_dtype(query)
    query, key, value = query.to(dtype), key.to(dtype), value.to(dtype)
    if query.size(-2) != key.size(-2):
        groups = query.size(-2) // key.size(-2)
        key = key.repeat_interleave(groups, dim=-2)  # [B, KV, Hq, C]
        value = value.repeat_interleave(groups, dim=-2)  # [B, KV, Hq, Cv]

    outs, lses = [], []
    for start in range(0, query.size(0), _MAX_BATCH_SIZE):
        batch = slice(start, start + _MAX_BATCH_SIZE)
        out, lse, *_ = torch.ops.aten._scaled_dot_product_efficient_attention(
            query=query[batch].transpose(1, 2),  # [B, Hq, Q, C]
            key=key[batch].transpose(1, 2),  # [B, Hq, KV, C]
            value=value[batch].transpose(1, 2),  # [B, Hq, KV, Cv]
            attn_bias=None,
            compute_log_sumexp=True,
            scale=scale,
        )  # [B, Hq, Q, Cv], [B, Hq, Q rounded up to 32]
        outs.append(out.transpose(1, 2))
        lses.append(lse[..., : query.size(1)].transpose(1, 2))
    if len(outs) == 1:
        return outs[0], lses[0]
    return torch.cat(outs), torch.cat(lses)


def _math_attention(
    query: Tensor,  # [B, Q, Hq, C]
    key: Tensor,  # [B, KV, Hkv, C]
    value: Tensor,  # [B, KV, Hkv, Cv]
    scale: float | None,
) -> tuple[Tensor, Tensor]:  # [B, Q, Hq, Cv], [B, Q, Hq]
    dtype = _output_dtype(query)
    with torch.autocast(query.device.type, enabled=False):
        query = query.float().unflatten(-2, (key.size(-2), -1))
        scale = query.size(-1) ** -0.5 if scale is None else scale
        logits = torch.einsum(
            "bqhgc,bkhc->bhgqk", query * scale, key.float()
        )  # [B, Hkv, G, Q, KV]
        lse = logits.logsumexp(dim=-1)  # [B, Hkv, G, Q]
        out = torch.einsum(
            "bhgqk,bkhc->bqhgc", logits.softmax(dim=-1), value.float()
        )  # [B, Q, Hkv, G, Cv]
    return out.flatten(2, 3).to(dtype), lse.flatten(1, 2).transpose(1, 2)
