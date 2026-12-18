# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: D101

from collections.abc import Sequence
from typing import Any, cast

import torch
from torch import Tensor
from torch.nn import GELU, Linear, Sequential

from sdm._attention.backends import (
    AttentionBackend,
    FP8AttentionBackend,
)
from sdm._attention.kv_cache import (
    Float8Tensor,
    KVCacheEntry,
    _PackedFloat8Value,
)
from sdm.nn import (
    SDPA,
    Attention,
    LogScale,
    QueryScaling,
    RMSNorm,
    RotaryEmbedding,
    TransformerBlock,
)

_GROUPED_QUERY_MODULES = frozenset(
    {Attention, SDPA, Linear, Sequential, GELU, RMSNorm, LogScale}
)


def _has_default_forward(
    module: torch.nn.Module, expected: type[torch.nn.Module]
) -> bool:
    return (
        type(module) is expected
        and getattr(module.forward, "__func__", None) is expected.forward
        and module._compiled_call_impl is None
    )


class _RoPERMSNorm(Sequential):
    def forward(self, input: Tensor) -> Tensor:  # noqa: A002
        rope, norm = self
        return norm(input, rope=rope)


class KumoTabularTransformerBlock(TransformerBlock):
    def __init__(
        self,
        channels: int,
        num_heads: int,
        query_scaling: QueryScaling | None,
        rope: RotaryEmbedding | None = None,
        attention_backend: str | AttentionBackend = "torch",
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        factory_kwargs: dict[str, Any] = {"device": device, "dtype": dtype}

        query_transforms: list[torch.nn.Module] = []
        key_transforms: list[torch.nn.Module] = []
        if rope is not None:
            query_transforms.append(rope)
            key_transforms.append(rope)
        query_transforms.append(
            RMSNorm(
                channels // num_heads,
                eps=1e-6,
                elementwise_affine=False,
                **factory_kwargs,
            )
        )
        key_transforms.append(
            RMSNorm(
                channels // num_heads,
                eps=1e-6,
                elementwise_affine=False,
                **factory_kwargs,
            )
        )

        mlp = Sequential(
            RMSNorm(channels, **factory_kwargs),
            Linear(channels, 2 * channels, **factory_kwargs),
            GELU(),
            Linear(2 * channels, channels, **factory_kwargs),
        )
        torch.nn.init.zeros_(cast(Linear, mlp[-1]).weight)
        torch.nn.init.zeros_(cast(Linear, mlp[-1]).bias)

        transform = Sequential if rope is None else _RoPERMSNorm
        super().__init__(
            channels=channels,
            num_query_heads=num_heads,
            mlp=mlp,
            query_norm=RMSNorm(channels, **factory_kwargs),
            key_value_norm=RMSNorm(channels, **factory_kwargs),
            query_transform=transform(*query_transforms),
            key_transform=transform(*key_transforms),
            query_scaling=query_scaling,
            attention_backend=attention_backend,
            **factory_kwargs,
        )

    def peak_bytes_per_example(
        self,
        element_size: int,
        query_length: int,
        key_value_length: int | None = None,
    ) -> int:
        r""":meta private:"""  # noqa: D415
        length = max(query_length, key_value_length or 0)
        return 8 * length * element_size * self.attn.q_dim

    def _replay_packed_queries(
        self, queries: Sequence[Tensor], entry: KVCacheEntry
    ) -> int:
        """Replay full query chunks with one physical cache batch."""
        if len(queries) < 2 or not queries[0].is_cuda:
            return 0
        attention = self.attn
        backend = attention.sdpa.backend
        query_norm = self.query_norm
        mlp = self.mlp
        if (
            torch.cuda.get_device_capability(queries[0].device) != (10, 7)
            or torch.is_grad_enabled()
            or self.training
            or type(backend) is not FP8AttentionBackend
            or backend.use_query_scale
            or getattr(backend.forward, "__func__", None)
            is not FP8AttentionBackend.forward
            or getattr(backend.supports, "__func__", None)
            is not FP8AttentionBackend.supports
            or not _has_default_forward(self, KumoTabularTransformerBlock)
            or getattr(self._forward, "__func__", None)
            is not TransformerBlock._forward
            or query_norm is None
            or attention.gate is not None
            or self.post_attn_norm is not None
            or attention.head_dim != 64
            or not isinstance(entry.key, Float8Tensor)
            or not isinstance(entry.value, _PackedFloat8Value)
            or entry.key.qdata.ndim != 3
            or any(
                type(module) not in _GROUPED_QUERY_MODULES
                or not _has_default_forward(module, type(module))
                or module.training
                for module in self.modules()
                if module is not self
            )
        ):
            return 0

        # Keep the original projected-query shape and attention split.
        shape = queries[0].shape
        if len(shape) != 2 or shape[0] != 128:
            return 0
        count = next(
            (i for i, query in enumerate(queries) if query.shape != shape),
            len(queries),
        )
        if count < 2:
            return 0
        group = queries[:count]
        projected = [
            attention._transform_query(
                attention._project_query(query_norm(query)), query_pos=None
            )
            for query in group
        ]
        if attention.query_scaling is not None:
            projected = [
                attention.query_scaling(query, key_len=entry.key.size(-3))
                for query in projected
            ]
        joined = torch.stack(projected)
        cache = entry._apply_tensor(lambda tensor: tensor.unsqueeze(0))
        arguments: dict[str, Any] = {
            "attn_mask": None,
            "seqused_key_value": None,
            "is_causal": False,
            "dropout_p": 0.0,
            "scale": attention.sdpa.scale,
        }
        if not backend.supports(joined, cache.key, cache.value, **arguments):
            return 0
        attended = backend.forward(
            joined,
            cache.key,
            cache.value,
            query_scale=cache.query_scale,
            **arguments,
        )
        for query, output in zip(group, attended, strict=True):
            torch.add(attention.out_lin(output.flatten(-2)), query, out=query)
            if mlp is not None:
                torch.add(query, mlp(query), out=query)
        return count


if __name__ == "__main__":
    from sdm.nn import LogScale
    from sdm.testing.memory import benchmark_transformer_block_memory_peak

    benchmark_transformer_block_memory_peak(
        block=lambda channels, num_heads: KumoTabularTransformerBlock(
            channels=channels,
            num_heads=num_heads,
            query_scaling=LogScale(num_heads=num_heads),
        ),
        channels_and_heads=[(256, 4), (512, 4)],
    )
