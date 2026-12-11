# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Experimental direct eager execution for the existing TabICLv2 blocks."""

from collections.abc import Callable
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor



def direct_forward(
    module: Any,
    packed: bool,
    residual_fusion: bool = False,
    ffn_fusion: bool = False,
) -> Callable[..., Tensor]:
    from benchmark.tabular.tabiclv2.kernels import (  # noqa: PLC0415
        add_norm,
        linear_gelu,
    )

    original = module.forward
    attn = module.attn
    # Read-only benchmark parameters, converted exactly as CUDA autocast does.
    qkv_weight = attn.qkv_lin.weight.detach().half()
    qkv_bias = attn.qkv_lin.bias.detach().half()
    out_weight = attn.out_lin.weight.detach().half()
    out_bias = attn.out_lin.bias.detach().half()
    w1 = module.mlp[1].weight.detach().half()
    b1 = module.mlp[1].bias.detach().half()
    w2 = module.mlp[3].weight.detach().half()
    b2 = module.mlp[3].bias.detach().half()
    channels, heads = attn.q_dim, attn.num_query_heads
    wq, wkv = qkv_weight[:channels], qkv_weight[channels:]
    bq, bkv = qkv_bias[:channels], qkv_bias[channels:]

    def forward(
        query: Tensor,
        key_value: Tensor | None = None,
        *,
        out: Tensor | None = None,
        batch_size_limit: int | str | None = None,
        return_key_value: bool = False,
        kv_cache_format: Any = None,
        **kwargs: Any,
    ) -> Tensor:
        if (
            torch.is_grad_enabled()
            or return_key_value
            or kwargs
            or not (
                torch.is_autocast_enabled("cuda")
                and torch.get_autocast_dtype("cuda") == torch.float16
            )
            or (key_value is not None and not isinstance(key_value, Tensor))
        ):
            return original(
                query=query,
                key_value=key_value,
                out=out,
                batch_size_limit=batch_size_limit,
                return_key_value=return_key_value,
                kv_cache_format=kv_cache_format,
                **kwargs,
            )
        self_attention = key_value is None
        prefix = (
            not self_attention
            and query.shape[:-2] == key_value.shape[:-2]
            and query.stride() == key_value.stride()
            and query.data_ptr() == key_value.data_ptr()
        )
        if self_attention:
            qn = module.query_norm.forward(query)
            q, k, v = F.linear(qn, qkv_weight, qkv_bias).chunk(3, dim=-1)
        else:
            if prefix and query.size(-2) >= key_value.size(-2):
                qn = module.query_norm.forward(query)
                kn = qn[..., : key_value.size(-2), :]
            elif prefix:
                kn = module.key_value_norm.forward(key_value)
                qn = kn[..., : query.size(-2), :]
            else:
                qn = module.query_norm.forward(query)
                kn = module.key_value_norm.forward(key_value)
            if packed and prefix and query.size(-2) >= key_value.size(-2):
                q, k, v = F.linear(qn, qkv_weight, qkv_bias).chunk(3, dim=-1)
                k, v = (
                    k[..., : key_value.size(-2), :],
                    v[..., : key_value.size(-2), :],
                )
            else:
                q = F.linear(qn, wq, bq)
                k, v = F.linear(kn, wkv, bkv).chunk(2, dim=-1)
        q = q.unflatten(-1, (heads, channels // heads))
        k = k.unflatten(-1, (heads, channels // heads))
        v = v.unflatten(-1, (heads, channels // heads))
        if attn.query_transform is not None:
            q = attn.query_transform.forward(q)
            k = attn.key_transform.forward(k)
        if attn.query_scaling is not None:
            q = attn.query_scaling.forward(q, key_len=k.size(-3))
        batch = (
            query.shape[:-2] if query.dim() >= k.dim() - 1 else k.shape[:-3]
        )
        qshape = (*batch, q.size(-3), channels)
        q = (
            q.expand(*batch, *q.shape[-3:])
            .reshape(-1, *q.shape[-3:])
            .transpose(1, 2)
        )
        k = (
            k.expand(*batch, *k.shape[-3:])
            .reshape(-1, *k.shape[-3:])
            .transpose(1, 2)
        )
        v = (
            v.expand(*batch, *v.shape[-3:])
            .reshape(-1, *v.shape[-3:])
            .transpose(1, 2)
        )
        attended = (
            F.scaled_dot_product_attention(q, k, v)
            .transpose(1, 2)
            .reshape(qshape)
        )
        attended = F.linear(attended, out_weight, out_bias)
        if residual_fusion:
            residual, hidden = add_norm(query, attended, module.mlp[0], out)
        else:
            residual = torch.add(attended, query, out=out)
            hidden = module.mlp[0].forward(residual)
        if ffn_fusion:
            hidden = linear_gelu(hidden, w1, b1)
        else:
            hidden = F.gelu(F.linear(hidden, w1, b1))
        return torch.add(residual, F.linear(hidden, w2, b2), out=out)

    return forward
