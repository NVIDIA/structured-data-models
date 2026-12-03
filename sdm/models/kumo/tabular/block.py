# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: D101

from collections.abc import Callable
from typing import Any, cast

import torch
from torch import Tensor
from torch.nn import GELU, Linear, Sequential

from sdm.nn import QueryScaling, RMSNorm, RotaryEmbedding, TransformerBlock

_rotary_pair: Callable[..., tuple[Tensor, Tensor]] | None = None
try:
    from sdm._kernels.triton.paired_rope_norm import (
        rotary_pair as _rotary_pair_impl,
    )
except ImportError:
    pass
else:
    _rotary_pair = _rotary_pair_impl


class _RoPERMSNorm(Sequential):
    def _compiled_pair(
        self,
        query: Tensor,
        key: Tensor,
        key_transform: torch.nn.Module | None,
    ) -> tuple[Tensor, Tensor] | None:
        if _rotary_pair is None or not isinstance(key_transform, _RoPERMSNorm):
            return None
        rope, norm = cast(RotaryEmbedding, self[0]), cast(RMSNorm, self[1])
        key_rope, key_norm = key_transform[0], cast(RMSNorm, key_transform[1])
        if (
            rope is key_rope
            and rope.layout == "split_half"
            and rope.rotary_channels == rope.channels == 64
            and norm.weight is None
            and key_norm.weight is None
            and norm.eps == key_norm.eps == 1e-6
            and torch.is_autocast_enabled("cuda")
            and torch.get_autocast_dtype("cuda") == torch.bfloat16
            and query.is_cuda
            and query.device == key.device
            and torch.cuda.get_device_capability(query.device) == (12, 0)
            and query.dtype == key.dtype == torch.bfloat16
            and query.ndim == key.ndim == 4
            and query.shape[-2:] == key.shape[-2:] == (4, 64)
            and 0 < query.size(1) <= key.size(1)
            and query.stride() == (query.size(1) * 256, 256, 64, 1)
            and key.stride() == (key.size(1) * 512, 512, 64, 1)
            and rope.inv_freq.device == query.device
            and rope.inv_freq.is_contiguous()
            and rope.inv_freq.dtype == torch.float32
        ):
            return _rotary_pair(query, key, rope.inv_freq, eps=norm.eps)
        return None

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
