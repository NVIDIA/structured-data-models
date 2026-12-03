# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: D101, D102

from typing import Any, Literal

import torch
from torch import Tensor

from sdm.nn import TransformerBlock
from sdm.nn.attention_backend import AttentionBackend, AttentionBackendName


class CrossChannelTransformerBlock(TransformerBlock):
    def peak_bytes_per_example(
        self,
        element_size: int,
        query_length: int,
        key_value_length: int | None = None,
    ) -> int:
        r""":meta private:"""  # noqa: D415
        length = max(query_length, key_value_length or 0)
        return 5 * length * element_size * self.attn.q_dim


class CrossChannelAttention(torch.nn.Module):
    def __init__(
        self,
        channels: int,
        num_heads: int,
        backend: AttentionBackendName | AttentionBackend = "torch",
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        factory_kwargs: dict[str, Any] = {"device": device, "dtype": dtype}
        self.block = CrossChannelTransformerBlock(
            channels=channels,
            num_query_heads=num_heads,
            mlp=None,
            backend=backend,
            **factory_kwargs,
        )
        torch.nn.init.xavier_uniform_(self.block.attn.qkv_lin.weight)
        torch.nn.init.zeros_(self.block.attn.qkv_lin.bias)
        self.block.attn.out_lin.reset_parameters()
        torch.nn.init.zeros_(self.block.attn.out_lin.bias)
        self.norm = torch.nn.LayerNorm(channels, **factory_kwargs)

    def forward(
        self,
        x: Tensor,  # [..., C, N, D]
        *,
        batch_size_limit: int | Literal["auto"] | None = "auto",
    ) -> Tensor:  # [..., C, N, D]
        x = x.transpose(-3, -2)  # [..., P, V, C]
        x = self.block(
            query=x,
            batch_size_limit=batch_size_limit,
            out=None if torch.is_grad_enabled() else x,
        ).transpose(-3, -2)
        return self.norm(x)


if __name__ == "__main__":
    from sdm.testing.memory import benchmark_transformer_block_memory_peak

    benchmark_transformer_block_memory_peak(
        block=lambda channels, num_heads: CrossChannelTransformerBlock(
            channels=channels,
            num_query_heads=num_heads,
            mlp=None,
        ),
        channels_and_heads=[(1024, 8)],
    )
