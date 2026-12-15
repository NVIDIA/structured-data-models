# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: D101

from typing import Any, cast

import torch
from torch.nn import GELU, Linear, Sequential

from sdm.nn import QueryScaling, RMSNorm, TransformerBlock
from sdm.nn.attention_backend import AttentionBackend


class KumoTabularTransformerBlock(TransformerBlock):
    def __init__(
        self,
        channels: int,
        num_heads: int,
        query_scaling: QueryScaling | None,
        attention_backend: str | AttentionBackend = "torch",
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        factory_kwargs: dict[str, Any] = {"device": device, "dtype": dtype}

        mlp = Sequential(
            RMSNorm(channels, **factory_kwargs),
            Linear(channels, 2 * channels, **factory_kwargs),
            GELU(),
            Linear(2 * channels, channels, **factory_kwargs),
        )
        torch.nn.init.zeros_(cast(Linear, mlp[-1]).weight)
        torch.nn.init.zeros_(cast(Linear, mlp[-1]).bias)

        # Query and key heads are rotated, if given a rotation, and then
        # normalized; `RMSNorm` fuses both:
        super().__init__(
            channels=channels,
            num_query_heads=num_heads,
            mlp=mlp,
            query_norm=RMSNorm(channels, **factory_kwargs),
            key_value_norm=RMSNorm(channels, **factory_kwargs),
            query_transform=RMSNorm(
                channels // num_heads,
                eps=1e-6,
                elementwise_affine=False,
                **factory_kwargs,
            ),
            key_transform=RMSNorm(
                channels // num_heads,
                eps=1e-6,
                elementwise_affine=False,
                **factory_kwargs,
            ),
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
