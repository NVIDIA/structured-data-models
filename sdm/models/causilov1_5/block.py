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

import math
from typing import Any

import torch
from torch import Tensor
from torch.nn import Sequential

from sdm.nn import QASSMax, QueryScaling, RMSNorm, SwiGLU, TransformerBlock


# TODO: This would be clearer as an option of `sdm.nn.QASSMax`, which only
# differs in how it turns the scale and gate MLP outputs into gains.
class BoundedQASSMax(QASSMax):
    def __init__(
        self,
        channels: int,
        num_heads: int,
        hidden_channels: int = 64,
        scale_limit: float = 8.0,
        gate_limit: float = 2.0,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__(
            channels=channels,
            num_heads=num_heads,
            hidden_channels=hidden_channels,
            device=device,
            dtype=dtype,
        )
        self.scale_limit = scale_limit
        self.gate_limit = gate_limit

    def forward(
        self,
        query: Tensor,  # [..., S, H, C]
        *,
        key_len: Tensor | int,  # [..., 1] or [..., S] or scalar
    ) -> Tensor:  # [..., S, H, C]
        r""":meta private:"""  # noqa: D415
        if isinstance(key_len, Tensor):
            log_key_len = key_len.float().clamp(min=1.0).log().to(query.dtype)
        else:
            log_key_len = query.new_tensor(math.log(max(key_len, 1)))
            log_key_len = log_key_len.view([1] * (query.dim() - 2))
        scale = self.scale(log_key_len.unsqueeze(-1))  # [..., S or 1, H * C]
        scale = scale.unflatten(-1, (query.size(-2), query.size(-1)))
        gate = self.gate(query)
        scale = self._bound(scale, limit=self.scale_limit)
        gate = self._bound(gate, limit=self.gate_limit)
        return query * (scale * gate)

    @staticmethod
    def _bound(x: Tensor, limit: float) -> Tensor:
        radius = math.log(limit)
        return (radius * (x.float() / radius).tanh()).exp().to(x.dtype)


class CausiloV1_5TransformerBlock(TransformerBlock):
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
        block=lambda channels, num_heads: CausiloV1_5TransformerBlock(
            channels=channels,
            num_heads=num_heads,
            query_scaling=BoundedQASSMax(
                channels=channels // num_heads,
                num_heads=num_heads,
            ),
        ),
        channels_and_heads=[(256, 4), (256, 8), (1024, 8)],
    )
