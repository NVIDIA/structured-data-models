# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: D101, D102

from typing import Any

import torch
from torch import Tensor
from torch.nn import Linear, ModuleList, Sequential, SiLU

from sdm.models.chronos3.block import (
    Chronos3TransformerBlock,
    SeriesPhase,
    _pair_speeds,
)
from sdm.nn import RMSNorm


class ICLBlock(torch.nn.Module):
    speeds: Tensor

    def __init__(
        self,
        channels: int,
        num_layers: int,
        num_heads: int,
        hidden_channels: int,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        factory_kwargs: dict[str, Any] = {"device": device, "dtype": dtype}

        # Time attention rotates the first half of each head by position:
        self.register_buffer(
            "speeds",
            _pair_speeds(channels // num_heads, theta=10_000)[0::2].to(device),
        )
        self.time_blocks = ModuleList(
            Chronos3TransformerBlock(
                channels=channels,
                num_heads=num_heads,
                mlp=None,
                **factory_kwargs,
            )
            for _ in range(num_layers)
        )
        self.group_blocks = ModuleList(
            Chronos3TransformerBlock(
                channels=channels,
                num_heads=num_heads,
                mlp=Sequential(
                    RMSNorm(channels, eps=1e-6, **factory_kwargs),
                    Linear(channels, hidden_channels, False, **factory_kwargs),
                    SiLU(),
                    Linear(hidden_channels, channels, False, **factory_kwargs),
                ),
                **factory_kwargs,
            )
            for _ in range(num_layers)
        )
        self.series_phases = ModuleList(
            SeriesPhase(channels, num_heads, **factory_kwargs)
            for _ in range(num_layers)
        )
        self.norm = RMSNorm(channels, eps=1e-6, **factory_kwargs)

    def forward(
        self,
        x: Tensor,  # [..., C, S, D]
        keep: Tensor,  # [..., C, S] (bool)
        pos: Tensor,  # [..., C, S]
        time_len: Tensor,  # [..., C]
        context: slice,  # The context patch positions.
        num_output_patches: int,  # The forecast positions at the end.
    ) -> Tensor:  # [..., C, num_output_patches, D]
        time_attn_mask = keep[..., None, None, :]  # [..., C, 1, 1, S]
        # Fused attention kernels need a mask with contiguous last dimension:
        group_attn_mask = keep.transpose(-2, -1).contiguous()  # [..., S, C]
        key_len = time_len[..., None]  # [..., C, 1]
        context_keep = keep[..., context]
        angle = pos.float()[..., None, None] * self.speeds  # [..., C, S, 1, R]
        cos, sin = angle.cos(), angle.sin()

        for i, (time_block, group_block, series_phase) in enumerate(
            zip(
                self.time_blocks,
                self.group_blocks,
                self.series_phases,
                strict=True,
            )
        ):
            out = None if torch.is_grad_enabled() else x
            if i < len(self.time_blocks) - 1:
                x = time_block(
                    query=x,
                    attn_mask=time_attn_mask,
                    query_rotation=(cos, sin),
                    key_len=key_len,
                    batch_size_limit="auto",
                    out=out,
                )
                source, start = x, context.start
            else:  # Only forecast positions:
                source, start = x, 0
                x = time_block(
                    query=x[..., -num_output_patches:, :],
                    key_value=x,
                    attn_mask=time_attn_mask,
                    query_rotation=(
                        cos[..., -num_output_patches:, :, :],
                        sin[..., -num_output_patches:, :, :],
                    ),
                    key_rotation=(cos, sin),
                    key_len=key_len,
                    batch_size_limit="auto",
                )
                group_attn_mask = group_attn_mask[..., -num_output_patches:, :]

            if x.size(-3) == 1:  # Each series attends only to itself:
                assert isinstance(group_block, Chronos3TransformerBlock)
                x = group_block.forward_single(x)
                continue
            rotation = series_phase(
                source[..., context, :],
                mask=context_keep,
                num_positions=x.size(-2),
                start=start,
            )
            x = group_block(
                query=x.transpose(-3, -2),  # [..., S, C, D]
                attn_mask=group_attn_mask[..., None, None, :],
                query_rotation=rotation,
                batch_size_limit="auto",
                out=None if torch.is_grad_enabled() else x.transpose(-3, -2),
            ).transpose(-3, -2)

        return self.norm(x)
