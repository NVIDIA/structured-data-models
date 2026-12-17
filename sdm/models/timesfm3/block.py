# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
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
from torch.nn import Linear, ReLU, Sequential

from sdm.nn import PlanarRotation, RMSNorm, SoftplusScale, TransformerBlock
from sdm.nn.rope import _RotationSequential


class TimesFM3TransformerBlock(TransformerBlock):
    def __init__(
        self,
        channels: int,
        num_heads: int,
        mlp: torch.nn.Module | None,
        planar_rotation: PlanarRotation | None = None,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        factory_kwargs: dict[str, Any] = {"device": device, "dtype": dtype}

        query_transforms: list[torch.nn.Module] = [
            RMSNorm(channels // num_heads, **factory_kwargs),
            SoftplusScale(
                channels=channels // num_heads,
                multiplier=1 / math.log(2),
                **factory_kwargs,
            ),
        ]
        key_transforms: list[torch.nn.Module] = [
            RMSNorm(channels // num_heads, **factory_kwargs)
        ]
        if planar_rotation is not None:
            query_transforms = [planar_rotation, *query_transforms]
            key_transforms = [planar_rotation, *key_transforms]

        norm = RMSNorm(channels, **factory_kwargs)
        super().__init__(
            channels=channels,
            num_query_heads=num_heads,
            mlp=mlp,
            query_norm=norm,
            key_value_norm=norm,
            post_attn_norm=RMSNorm(channels, **factory_kwargs),
            query_transform=_RotationSequential(*query_transforms),
            key_transform=_RotationSequential(*key_transforms),
            scale=1.0,
            bias=False,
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
        factor = 9 if element_size <= 2 else 8
        return factor * length * element_size * self.attn.q_dim


if __name__ == "__main__":
    from sdm.testing.memory import benchmark_transformer_block_memory_peak

    benchmark_transformer_block_memory_peak(
        block=lambda channels, num_heads: TimesFM3TransformerBlock(
            channels=channels,
            num_heads=num_heads,
            mlp=None,
        ),
        channels_and_heads=[(1280, 16)],
    )
    benchmark_transformer_block_memory_peak(
        block=lambda channels, num_heads: TimesFM3TransformerBlock(
            channels=channels,
            num_heads=num_heads,
            mlp=Sequential(
                RMSNorm(channels),
                Linear(channels, channels, bias=False),
                ReLU(),
                Linear(channels, channels, bias=False),
                RMSNorm(channels),
            ),
        ),
        channels_and_heads=[(1280, 16)],
    )
