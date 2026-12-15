# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: D101

from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.nn import Linear, Sequential, SiLU

from sdm.nn import (
    LogScale,
    RMSNorm,
    RotaryEmbedding,
    Rotation,
    TransformerBlock,
)


class SeriesPhase(torch.nn.Module):
    """Rotations from the phases of each series' observed context.

    One angle per series, head and rotated channel pair is read from the
    series' observed context patches, at the frequencies of the group
    attention's rotary embedding. Group attention rotates queries and keys by
    these angles.
    """

    def __init__(
        self,
        channels: int,
        num_heads: int,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.signal = torch.nn.Parameter(
            torch.zeros(num_heads, channels, device=device, dtype=dtype)
        )

    def forward(
        self,
        x: Tensor,  # [..., C, N, D]
        mask: Tensor,  # [..., C, N] (bool)
        speeds: Tensor,  # [D // H // 4]
        num_positions: int,
        start: int = 0,
    ) -> Rotation:  # [..., S or 1, C, H, D // H // 4]
        """The rotation for ``num_positions`` positions.

        Positions before ``start`` are not rotated.
        """
        device = x.device.type
        dtype = (
            torch.get_autocast_dtype(device)
            if torch.is_autocast_enabled(device)
            else x.dtype
        )
        num_patches = x.size(-2)
        x = x.float()
        u = (x @ self.signal.float().T) * x.square().mean(-1, True).add(
            1e-6
        ).rsqrt()
        u = u * mask.unsqueeze(-1)  # [..., C, N, H]
        count = mask.sum(-1).clamp(min=1)[..., None, None]
        time = torch.arange(num_patches, device=x.device) - num_patches
        clock = time.float()[:, None] * speeds  # [N, D // H // 4]
        sums = u.transpose(-1, -2) @ torch.cat([clock.cos(), clock.sin()], -1)
        real, imag = sums.chunk(2, dim=-1)  # [..., C, H, D // H // 4]
        # The unit phasor of each angle is its cosine and sine:
        real, imag = 1 + real / count, -imag / count
        norm = real.square() + imag.square()
        inv = norm.clamp(min=torch.finfo(norm.dtype).tiny).rsqrt()
        cos = (real * inv).where(norm > 0, 1.0).unsqueeze(-4).to(dtype)
        sin = (imag * inv).unsqueeze(-4).to(dtype)
        if start > 0:  # Prefix positions are not rotated:
            pos = torch.arange(num_positions, device=x.device)
            rotated = (pos >= start)[:, None, None, None]  # [S, 1, 1, 1]
            cos, sin = cos.where(rotated, 1.0), sin.where(rotated, 0.0)
        return Rotation(cos=cos, sin=sin)


class _NormRoPE(Sequential):
    def forward(
        self,
        input: Tensor,  # noqa: A002
        pos: Tensor | Rotation | None = None,
    ) -> Tensor:
        norm, rope = self
        return rope(norm(input), pos=pos)


class Chronos3TransformerBlock(TransformerBlock):
    def __init__(
        self,
        channels: int,
        num_heads: int,
        mlp: torch.nn.Module | None,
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
            mlp=mlp,
            query_norm=norm,
            key_value_norm=norm,
            query_transform=_NormRoPE(
                RMSNorm(head_channels, eps=1e-6, **factory_kwargs),
                rope,
            ),
            key_transform=_NormRoPE(
                RMSNorm(head_channels, eps=1e-6, **factory_kwargs),
                rope,
            ),
            query_scaling=LogScale(num_heads, **factory_kwargs),
            scale=1.0,
            bias=False,
            **factory_kwargs,
        )

    def forward_single(
        self,
        x: Tensor,  # [..., D]
    ) -> Tensor:  # [..., D]
        """The forward pass for attention over a single key.

        Each query attends only to its own key, so only values are projected.
        """
        assert self.query_norm is not None
        weight = self.attn.qkv_lin.weight[-x.size(-1) :]
        x = x + self.attn.out_lin(F.linear(self.query_norm(x), weight))
        return x if self.mlp is None else x + self.mlp(x)

    def peak_bytes_per_example(
        self,
        element_size: int,
        query_length: int,
        key_value_length: int | None = None,
    ) -> int:
        r""":meta private:"""  # noqa: D415
        length = max(query_length, key_value_length or 0)
        factor = 8 if self.mlp is None else 10
        return factor * length * element_size * self.attn.q_dim


def _pair_speeds(channels: int, theta: float) -> Tensor:
    arange = torch.arange(0, channels, 2, dtype=torch.int64).float()
    return 1.0 / (theta ** (arange / channels))


def _rotary_embedding(
    channels: int,
    parity: int,
    device: torch.device | str | None = None,
) -> RotaryEmbedding:
    # Upstream rotates every other pair of one frequency ladder per head, the
    # even pairs by time and the odd pairs by series phase. The checkpoint
    # permutes channels so that these pairs lead (see ``remap_ckpt``):
    return RotaryEmbedding(
        channels=channels,
        layout="split_half",
        requires_grad=False,
        inv_freq=_pair_speeds(channels, theta=10_000)[parity::2],
        device=device,
    )


if __name__ == "__main__":
    from sdm.testing.memory import benchmark_transformer_block_memory_peak

    benchmark_transformer_block_memory_peak(
        block=lambda channels, num_heads: Chronos3TransformerBlock(
            channels=channels,
            num_heads=num_heads,
            mlp=None,
            rope=_rotary_embedding(channels // num_heads, parity=0),
        ),
        channels_and_heads=[(768, 12)],
    )
    benchmark_transformer_block_memory_peak(
        block=lambda channels, num_heads: Chronos3TransformerBlock(
            channels=channels,
            num_heads=num_heads,
            mlp=Sequential(
                RMSNorm(channels, eps=1e-6),
                Linear(channels, 4 * channels, bias=False),
                SiLU(),
                Linear(4 * channels, channels, bias=False),
            ),
            rope=_rotary_embedding(channels // num_heads, parity=1),
        ),
        channels_and_heads=[(768, 12)],
    )
