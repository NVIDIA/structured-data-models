# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: D102

from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.nn import Linear, Sequential, SiLU

from sdm.nn import LogScale, RMSNorm, RotaryEmbedding, TransformerBlock


def pair_speeds(channels: int, theta: float) -> Tensor:  # noqa: D103
    arange = torch.arange(0, channels, 2, dtype=torch.int64).float()
    return 1.0 / (theta ** (arange / channels))


class SeriesPhase(torch.nn.Module):
    """Per-series angles by which group attention rotates queries and keys.

    One angle per series, head and odd channel pair is read from the series'
    observed context patches. Even channel pairs are not rotated.
    """

    speeds: Tensor

    def __init__(
        self,
        channels: int,
        num_heads: int,
        theta: float,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.signal = torch.nn.Parameter(
            torch.zeros(num_heads, channels, device=device, dtype=dtype)
        )
        self.register_buffer(
            "speeds",
            pair_speeds(channels // num_heads, theta)[1::2].to(device),
        )

    def forward(
        self,
        x: Tensor,  # [..., N, C]
        mask: Tensor,  # [..., N] (bool)
    ) -> tuple[Tensor, Tensor]:  # [..., H, C // H // 4]
        num_patches = x.size(-2)
        x = x.float()
        u = (x @ self.signal.float().T) * x.square().mean(-1, True).add(
            1e-6
        ).rsqrt()
        u = u * mask.unsqueeze(-1)  # [..., N, H]
        count = mask.sum(-1).clamp(min=1)[..., None, None]
        time = torch.arange(num_patches, device=x.device) - num_patches
        clock = time.float()[:, None] * self.speeds  # [N, C // H // 4]
        sums = u.transpose(-1, -2) @ torch.cat([clock.cos(), clock.sin()], -1)
        real, imag = sums.chunk(2, dim=-1)  # [..., H, C // H // 4]
        real, imag = 1 + real / count, -imag / count
        norm = real.square() + imag.square()
        inv = norm.clamp(min=torch.finfo(norm.dtype).tiny).rsqrt()
        return (real * inv).where(norm > 0, 1.0), imag * inv


class _NormRoPE(torch.nn.Module):
    def __init__(self, norm: RMSNorm, rope: RotaryEmbedding) -> None:
        super().__init__()
        self.norm = norm
        self.rope = rope

    def forward(
        self,
        x: Tensor,  # [..., S, H, C // H]
        pos: Tensor | None = None,  # [..., S]
    ) -> Tensor:  # [..., S, H, C // H]
        return self.rope(self.norm(x), pos=pos)


class TimeBlock(TransformerBlock):
    """Attention over the positions of each series."""

    def __init__(
        self,
        channels: int,
        num_heads: int,
        rope: RotaryEmbedding,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        factory_kwargs: dict[str, Any] = {"device": device, "dtype": dtype}
        norm = RMSNorm(channels, eps=1e-6, **factory_kwargs)
        head_channels = channels // num_heads
        super().__init__(
            channels=channels,
            num_query_heads=num_heads,
            mlp=None,
            query_norm=norm,
            key_value_norm=norm,
            query_transform=_NormRoPE(
                RMSNorm(head_channels, eps=1e-6, **factory_kwargs), rope
            ),
            key_transform=_NormRoPE(
                RMSNorm(head_channels, eps=1e-6, **factory_kwargs), rope
            ),
            query_scaling=LogScale(num_heads, **factory_kwargs),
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
        return 7 * length * element_size * self.attn.q_dim


class GroupBlock(TransformerBlock):
    """Attention over the series of a group at each position.

    Queries and keys are rotated by the phases of their series, and a
    feed-forward network follows the attention.
    """

    def __init__(
        self,
        channels: int,
        num_heads: int,
        hidden_channels: int,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        factory_kwargs: dict[str, Any] = {"device": device, "dtype": dtype}
        norm = RMSNorm(channels, eps=1e-6, **factory_kwargs)
        head_channels = channels // num_heads
        super().__init__(
            channels=channels,
            num_query_heads=num_heads,
            mlp=Sequential(
                RMSNorm(channels, eps=1e-6, **factory_kwargs),
                Linear(channels, hidden_channels, False, **factory_kwargs),
                SiLU(),
                Linear(hidden_channels, channels, False, **factory_kwargs),
            ),
            query_norm=norm,
            key_value_norm=norm,
            query_transform=RMSNorm(head_channels, eps=1e-6, **factory_kwargs),
            key_transform=RMSNorm(head_channels, eps=1e-6, **factory_kwargs),
            query_scaling=LogScale(num_heads, **factory_kwargs),
            scale=1.0,
            bias=False,
            **factory_kwargs,
        )
        self.series_phase = SeriesPhase(
            channels, num_heads, theta=10_000, **factory_kwargs
        )

    def rotation(
        self,
        x: Tensor,  # [G, V, N, C]
        mask: Tensor,  # [G, V, N] (bool)
        num_positions: int,
        start: int = 0,
    ) -> tuple[Tensor, Tensor]:  # [G, S, V, H, C // H // 2]
        """Rotation tables by the series phases read from context patches.

        Odd channel pairs are rotated at positions from ``start`` on.
        """
        device = x.device.type
        dtype = (
            torch.get_autocast_dtype(device)
            if torch.is_autocast_enabled(device)
            else x.dtype
        )
        cos, sin = self.series_phase(x, mask)  # [G, V, H, C // H // 4]
        cos = torch.stack([torch.ones_like(cos), cos], dim=-1).flatten(-2)
        sin = torch.stack([torch.zeros_like(sin), sin], dim=-1).flatten(-2)
        cos, sin = cos[:, None].to(dtype), sin[:, None].to(dtype)
        if start > 0:  # Prefix positions are not rotated:
            pos = torch.arange(num_positions, device=x.device)
            rotated = (pos >= start)[:, None, None, None]
            cos, sin = cos.where(rotated, 1.0), sin.where(rotated, 0.0)
        return cos, sin

    def forward_single(
        self,
        x: Tensor,  # [..., C]
    ) -> Tensor:  # [..., C]
        """The forward pass for groups of a single series.

        A series attends only to itself, so only values are projected.
        """
        assert self.query_norm is not None
        assert self.mlp is not None
        weight = self.attn.qkv_lin.weight[-x.size(-1) :]
        x = x + self.attn.out_lin(F.linear(self.query_norm(x), weight))
        return x + self.mlp(x)

    def peak_bytes_per_example(
        self,
        element_size: int,
        query_length: int,
        key_value_length: int | None = None,
    ) -> int:
        r""":meta private:"""  # noqa: D415
        length = max(query_length, key_value_length or 0)
        return 10 * length * element_size * self.attn.q_dim
