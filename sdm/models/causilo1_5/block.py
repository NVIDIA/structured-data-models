# Portions derived from Causilo:
# Copyright 2026 Nums AI Inc.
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

from typing import Any

import torch
from torch.nn import Sequential

from sdm.nn import (
    BoundedQASSMax,
    QueryScaling,
    RMSNorm,
    SwiGLU,
    TransformerBlock,
)


class Causilo1_5TransformerBlock(TransformerBlock):
    def __init__(
        self,
        channels: int,
        num_heads: int,
        query_scaling: QueryScaling | None,
        mlp: bool = True,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        factory_kwargs: dict[str, Any] = {"device": device, "dtype": dtype}

        norm = RMSNorm(channels, eps=1e-5, **factory_kwargs)
        head_norm = RMSNorm(
            channels // num_heads,
            eps=torch.finfo(torch.float32).eps,
            elementwise_affine=False,
        )
        super().__init__(
            channels=channels,
            num_query_heads=num_heads,
            mlp=Sequential(
                RMSNorm(channels, eps=1e-5, **factory_kwargs),
                SwiGLU(channels, 2 * channels, **factory_kwargs),
            )
            if mlp
            else None,
            query_norm=norm,
            key_value_norm=norm,
            query_transform=head_norm,
            key_transform=head_norm,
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
        # On an L4, this was within 1% of column broadcast at 8,192 rows
        # in FP32 and under FP16/BF16 autocast. Row attention and column
        # gather had headroom.
        length = max(query_length, key_value_length or 0)
        return 9 * length * element_size * self.attn.q_dim


if __name__ == "__main__":
    from sdm.testing.memory import benchmark_transformer_block_memory_peak

    benchmark_transformer_block_memory_peak(
        block=lambda channels, num_heads: Causilo1_5TransformerBlock(
            channels=channels,
            num_heads=num_heads,
            query_scaling=BoundedQASSMax(
                channels=channels // num_heads,
                num_heads=num_heads,
            ),
        ),
        channels_and_heads=[(256, 4), (256, 8), (1024, 8)],
    )
