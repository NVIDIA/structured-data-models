# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: D101

import math
from typing import Any

import torch
from torch import Tensor
from torch.nn import Sequential

from sdm.nn import (
    PlanarRotation,
    RMSNorm,
    SoftplusScale,
    SwiGLU,
    TransformerBlock,
)
from sdm.nn.attention_backend import AttentionBackend


class _RotaryFirst(Sequential):
    def forward(
        self,
        input: Tensor,  # noqa: A002
        rotation: tuple[Tensor, Tensor] | None = None,
    ) -> Tensor:
        rotary, *transforms = self
        x = input if rotation is None else rotary(input, rotation=rotation)
        for transform in transforms:
            x = transform(x)
        return x


class TabFMTransformerBlock(TransformerBlock):
    def __init__(
        self,
        channels: int,
        num_heads: int,
        rotary: PlanarRotation | None = None,
        attention_backend: str | AttentionBackend = "torch",
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        factory_kwargs: dict[str, Any] = {"device": device, "dtype": dtype}

        query_transforms: list[torch.nn.Module] = [
            RMSNorm(channels // num_heads, eps=1e-6, **factory_kwargs),
            SoftplusScale(
                channels=channels // num_heads,
                multiplier=1.442695041 / math.sqrt(channels // num_heads),
                **factory_kwargs,
            ),
        ]
        key_transforms: list[torch.nn.Module] = [
            RMSNorm(channels // num_heads, eps=1e-6, **factory_kwargs),
        ]
        transform = Sequential
        if rotary is not None:
            query_transforms = [rotary, *query_transforms]
            key_transforms = [rotary, *key_transforms]
            transform = _RotaryFirst

        norm = RMSNorm(channels, eps=1e-6, **factory_kwargs)
        super().__init__(
            channels=channels,
            num_query_heads=num_heads,
            mlp=Sequential(
                RMSNorm(channels, eps=1e-6, **factory_kwargs),
                SwiGLU(channels, 4 * channels, **factory_kwargs),
                RMSNorm(channels, eps=1e-6, **factory_kwargs),
            ),
            query_norm=norm,
            key_value_norm=norm,
            post_attn_norm=RMSNorm(channels, eps=1e-6, **factory_kwargs),
            query_transform=transform(*query_transforms),
            key_transform=transform(*key_transforms),
            scale=1.0,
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
        return 17 * length * element_size * self.attn.q_dim


if __name__ == "__main__":
    from sdm.testing.memory import benchmark_transformer_block_memory_peak

    benchmark_transformer_block_memory_peak(
        block=lambda channels, num_heads: TabFMTransformerBlock(
            channels=channels,
            num_heads=num_heads,
        ),
        channels_and_heads=[(256, 4), (256, 8)],
    )
