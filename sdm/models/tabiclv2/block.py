# Copyright (c) 2025, Soda team @ Inria
# Licensed under the BSD 3-Clause License; see LICENSE.

# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: D101

from typing import Any, cast

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.nn import GELU, LayerNorm, Linear, Sequential
from torch.nn.modules import module as module_hooks

from sdm._kernels import eager_transformer
from sdm._kernels.eager_transformer import layer_norm_cast, linear_gelu
from sdm.cache import KVCacheEntry
from sdm.nn import SDPA, Attention, QASSMax, RotaryEmbedding, TransformerBlock
from sdm.nn.attention_backend import AttentionBackend, TorchAttentionBackend


class _LayerNorm(LayerNorm):
    def forward(self, input: torch.Tensor) -> torch.Tensor:  # noqa: A002
        return layer_norm_cast(input, self.weight, self.bias, self.eps)


class _MLP(Sequential):
    def forward(self, input: torch.Tensor) -> torch.Tensor:  # noqa: A002
        if len(self) != 4:
            return super().forward(input)
        norm, first, activation, last = self
        if (
            not torch.is_grad_enabled()
            and input.is_cuda
            and torch.is_autocast_enabled("cuda")
            and torch.get_autocast_dtype("cuda") == torch.float16
            and not module_hooks._global_forward_hooks
            and not module_hooks._global_forward_pre_hooks
            and type(first) is Linear
            and type(activation) is GELU
            and activation.approximate == "none"
            and not any(
                "forward" in layer.__dict__
                or layer._forward_hooks
                or layer._forward_pre_hooks
                for layer in (first, activation)
            )
        ):
            return last(linear_gelu(norm(input), first.weight, first.bias))
        return super().forward(input)

    def _layers(
        self, projection: Linear, channels: int
    ) -> tuple[_LayerNorm, Linear, Linear] | None:
        if len(self) != 4:
            return None
        norm, first, activation, last = self
        if (
            type(norm) is not _LayerNorm
            or type(first) is not Linear
            or type(last) is not Linear
            or type(projection) is not Linear
            or type(activation) is not GELU
            or activation.approximate != "none"
            or first.weight.shape != (2 * channels, channels)
            or last.weight.shape != (channels, 2 * channels)
            or any(
                "forward" in layer.__dict__
                or layer._forward_hooks
                or layer._forward_pre_hooks
                for layer in (self, *self, projection)
            )
        ):
            return None
        return norm, first, last

    def _forward_attention(
        self,
        attention: Tensor,
        query: Tensor,
        projection: Linear,
        out: Tensor | None,
    ) -> Tensor | None:
        layers = self._layers(projection, query.size(-1))
        if layers is None:
            return None
        norm, first, last = layers
        result = eager_transformer.project_add_norm(
            attention,
            query,
            projection.weight,
            projection.bias,
            norm.weight,
            norm.bias,
            norm.eps,
            out,
        )
        if result is None:
            return None
        residual, normalized = result
        hidden = linear_gelu(normalized, first.weight, first.bias)
        return eager_transformer.linear_add(
            hidden, last.weight, last.bias, residual, out
        )


class TabICLv2TransformerBlock(TransformerBlock):
    def __init__(
        self,
        channels: int,
        num_heads: int,
        norm_bias: bool,
        qassmax: bool,
        rope: RotaryEmbedding | None = None,
        attention_backend: str | AttentionBackend = "torch",
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        factory_kwargs: dict[str, Any] = {"device": device, "dtype": dtype}

        norm = _LayerNorm(channels, bias=norm_bias, **factory_kwargs)
        mlp = _MLP(
            _LayerNorm(channels, bias=norm_bias, **factory_kwargs),
            Linear(channels, 2 * channels, **factory_kwargs),
            GELU(),
            Linear(2 * channels, channels, **factory_kwargs),
        )
        torch.nn.init.zeros_(cast(Linear, mlp[-1]).weight)
        torch.nn.init.zeros_(cast(Linear, mlp[-1]).bias)

        super().__init__(
            channels=channels,
            num_query_heads=num_heads,
            mlp=mlp,
            query_norm=norm,
            key_value_norm=norm,
            query_scaling=QASSMax(
                channels=channels // num_heads,
                num_heads=num_heads,
                **factory_kwargs,
            )
            if qassmax
            else None,
            query_transform=rope,
            key_transform=rope,
            attention_backend=attention_backend,
            **factory_kwargs,
        )

    def _forward(
        self,
        query: Tensor,
        key_value: Tensor | KVCacheEntry | None = None,
        *args: Any,
        **kwargs: Any,
    ) -> Tensor | tuple[Tensor, KVCacheEntry]:
        attn = self.attn
        if (
            args
            or torch.is_grad_enabled()
            or torch.compiler.is_compiling()
            or not query.is_cuda
            or not torch.is_autocast_enabled("cuda")
            or torch.get_autocast_dtype("cuda") != torch.float16
            or query.dtype not in {torch.float16, torch.float32}
            or query.numel() == 0
            or (query.size(-1) == 512 and query.size(-2) > 512)
            or (key_value is not None and not isinstance(key_value, Tensor))
            or type(attn) is not Attention
            or type(attn.sdpa.backend) is not TorchAttentionBackend
            or attn.gate is not None
            or attn.num_query_heads != attn.num_key_value_heads
            or type(attn.qkv_lin) is not Linear
            or type(self.query_norm) is not _LayerNorm
            or self.query_norm is not self.key_value_norm
            or self.post_attn_norm is not None
            or self.mlp is None
            or kwargs.get("return_key_value", False)
            or kwargs.get("is_causal", False)
            or any(
                kwargs.get(name) is not None
                for name in (
                    "seqused_key_value",
                    "attn_mask",
                    "query_pos",
                    "key_pos",
                    "kv_cache_format",
                )
            )
            or module_hooks._global_forward_hooks
            or module_hooks._global_forward_pre_hooks
            or any(
                "forward" in layer.__dict__
                or layer._forward_hooks
                or layer._forward_pre_hooks
                for layer in (attn, attn.qkv_lin, self.query_norm)
            )
        ):
            return super()._forward(query, key_value, *args, **kwargs)

        assert key_value is None or isinstance(key_value, Tensor)
        channels = attn.q_dim
        norm = self.query_norm
        prefix = (
            key_value is not None
            and query.shape[:-2] == key_value.shape[:-2]
            and query.size(-1) == key_value.size(-1)
            and query.stride() == key_value.stride()
            and query.device == key_value.device
            and query.dtype == key_value.dtype
            and query.data_ptr() == key_value.data_ptr()
        )
        weight, bias = attn.qkv_lin.weight, attn.qkv_lin.bias
        rope = attn.query_transform
        if (
            channels == 128
            and query.dtype == torch.float16
            and query.size(-2) >= 8192
            and query.is_contiguous()
            and isinstance(key_value, Tensor)
            and key_value.size(-2) == 128
            and attn.num_query_heads == 8
            and rope is None
            and attn.key_transform is None
            and attn.query_scaling is None
            and type(attn.sdpa) is SDPA
            and attn.sdpa.scale is None
            and (not attn.sdpa.training or attn.sdpa.dropout == 0)
            and not attn.sdpa._forward_hooks
            and not attn.sdpa._forward_pre_hooks
            and "forward" not in attn.sdpa.__dict__
            and "forward" not in attn.sdpa.backend.__dict__
            and type(self.mlp) is _MLP
            and eager_transformer.supported(query)
        ):
            layers = self.mlp._layers(attn.out_lin, channels)
            if layers is not None:
                mlp_norm, first, last = layers
                normalized = norm(key_value)
                k, v = F.linear(
                    normalized,
                    weight[channels:],
                    None if bias is None else bias[channels:],
                ).chunk(2, dim=-1)
                del normalized
                result = eager_transformer.cross_attention_block(
                    query=query,
                    key=k,
                    value=v,
                    norm_weight=norm.weight,
                    norm_bias=norm.bias,
                    qkv_weight=weight,
                    qkv_bias=bias,
                    projection_weight=attn.out_lin.weight,
                    projection_bias=attn.out_lin.bias,
                    mlp_norm_weight=mlp_norm.weight,
                    mlp_norm_bias=mlp_norm.bias,
                    first_weight=first.weight,
                    first_bias=first.bias,
                    last_weight=last.weight,
                    last_bias=last.bias,
                    eps=norm.eps,
                    mlp_eps=mlp_norm.eps,
                    out=kwargs.get("out"),
                )
                if result is not None:
                    return result
                del k, v
        projected = None
        if (
            channels == 128
            and attn.num_query_heads == 8
            and (key_value is None or prefix)
            and type(rope) is RotaryEmbedding
            and attn.key_transform is rope
            and rope.layout == "split_half"
            and rope.channels == rope.rotary_channels == 16
            and rope.inv_freq.shape == (8,)
            and rope.inv_freq.device == query.device
            and rope.inv_freq.dtype in {torch.float16, torch.float32}
            and not rope._forward_hooks
            and not rope._forward_pre_hooks
            and "forward" not in rope.__dict__
        ):
            source = (
                key_value
                if prefix and key_value.size(-2) > query.size(-2)
                else query
            )
            projected = eager_transformer.norm_qkv_rope(
                source,
                norm.weight,
                norm.bias,
                weight,
                bias,
                rope._get_tables(source.size(-2)),
                norm.eps,
            )
            if projected is not None:
                q, k, v = projected.chunk(3, dim=-1)
                q = q[..., : query.size(-2), :]
                if key_value is not None:
                    k, v = (
                        k[..., : key_value.size(-2), :],
                        v[..., : key_value.size(-2), :],
                    )
        if projected is None:
            if key_value is None or (
                prefix and query.size(-2) >= key_value.size(-2)
            ):
                q, k, v = F.linear(norm(query), weight, bias).chunk(3, dim=-1)
                if key_value is not None:
                    k, v = (
                        k[..., : key_value.size(-2), :],
                        v[..., : key_value.size(-2), :],
                    )
            else:
                if prefix:
                    key_norm = norm(key_value)
                    query_norm = key_norm[..., : query.size(-2), :]
                else:
                    key_norm = norm(key_value)
                    query_norm = norm(query)
                q = F.linear(
                    query_norm,
                    weight[:channels],
                    None if bias is None else bias[:channels],
                )
                k, v = F.linear(
                    key_norm,
                    weight[channels:],
                    None if bias is None else bias[channels:],
                ).chunk(2, dim=-1)
                del key_norm, query_norm
        heads = attn.num_query_heads
        q, k, v = (
            t.unflatten(-1, (heads, channels // heads)) for t in (q, k, v)
        )
        if projected is None:
            if attn.query_transform is not None:
                q = attn.query_transform(q)
            if attn.key_transform is not None:
                k = attn.key_transform(k)
        if attn.query_scaling is not None:
            q = attn.query_scaling(q, key_len=k.size(-3))
        attended = attn.sdpa(q, k, v).flatten(-2, -1)
        del q, k, v, projected
        out = kwargs.get("out")
        if type(self.mlp) is _MLP:
            result = self.mlp._forward_attention(
                attended, query, attn.out_lin, out
            )
            if result is not None:
                return result
        attended = attn.out_lin(attended)
        residual = torch.add(attended, query, out=out)
        return torch.add(residual, self.mlp(residual), out=out)

    def peak_bytes_per_example(
        self,
        element_size: int,
        query_length: int,
        key_value_length: int | None = None,
    ) -> int:
        r""":meta private:"""  # noqa: D415
        length = max(query_length, key_value_length or 0)
        factor = 10 if element_size <= 2 else 8
        return factor * length * element_size * self.attn.q_dim


if __name__ == "__main__":
    from sdm.testing.memory import benchmark_transformer_block_memory_peak

    benchmark_transformer_block_memory_peak(
        block=lambda channels, num_heads: TabICLv2TransformerBlock(
            channels=channels,
            num_heads=num_heads,
            norm_bias=True,
            qassmax=True,
        ),
        channels_and_heads=[(128, 8), (512, 8)],
    )
