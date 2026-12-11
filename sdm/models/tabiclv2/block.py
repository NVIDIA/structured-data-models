# Copyright (c) 2025, Soda team @ Inria
# Licensed under the BSD 3-Clause License; see LICENSE.

# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: D101

from typing import Any, cast

import torch
from torch.nn import GELU, LayerNorm, Linear, Sequential
from torch.nn.modules import module as module_hooks

from sdm._kernels.eager_transformer import layer_norm_cast, linear_gelu
from sdm.nn import QASSMax, RotaryEmbedding, TransformerBlock
from sdm.nn.attention_backend import AttentionBackend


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
