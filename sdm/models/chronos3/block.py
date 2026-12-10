# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: D102

from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.nn import Linear

from sdm.nn import LogScale, RMSNorm, RotaryEmbedding


def turn_odd_(x: Tensor, cos: Tensor, sin: Tensor) -> None:
    """Rotate the channel pairs ``(i, i + C / 2)`` of ``x`` for odd ``i``.

    Rotates in place, by angles of shape ``[..., C / 4]``.
    """
    x1, x2 = x.unflatten(-1, (2, -1, 2))[..., 1].unbind(-2)
    out1 = torch.addcmul(x1 * cos, x2, sin, value=-1)
    out2 = torch.addcmul(x2 * cos, x1, sin)
    x1.copy_(out1)
    x2.copy_(out2)


def pair_speeds(channels: int, theta: float) -> Tensor:  # noqa: D103
    arange = torch.arange(0, channels, 2, dtype=torch.int64).float()
    return 1.0 / (theta ** (arange / channels))


class Attention(torch.nn.Module):
    """Pre-norm self-attention with QK-norm and logarithmic query scaling."""

    def __init__(
        self,
        channels: int,
        num_heads: int,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        factory_kwargs: dict[str, Any] = {"device": device, "dtype": dtype}
        self.num_heads = num_heads
        self.head_dim = channels // num_heads
        self.norm = RMSNorm(channels, eps=1e-6, **factory_kwargs)
        self.qkv_lin = Linear(channels, 3 * channels, False, **factory_kwargs)
        self.out_lin = Linear(channels, channels, False, **factory_kwargs)
        self.query_norm = RMSNorm(self.head_dim, eps=1e-6, **factory_kwargs)
        self.key_norm = RMSNorm(self.head_dim, eps=1e-6, **factory_kwargs)
        self.query_scaling = LogScale(num_heads, **factory_kwargs)

    def project(
        self,
        x: Tensor,  # [..., S, C]
        key_len: Tensor,  # [..., S] or [..., 1]
        num_queries: int | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:  # [..., S, H, C // H]
        x = self.norm(x)
        query, key, value = (
            self.qkv_lin(x)
            .unflatten(-1, (3, self.num_heads, self.head_dim))
            .unbind(-3)
        )
        if num_queries is not None:
            query = query[..., -num_queries:, :, :]
            key_len = key_len[..., -num_queries:]
        query = self.query_scaling(self.query_norm(query), key_len=key_len)
        return query, self.key_norm(key), value

    def attend(
        self,
        query: Tensor,  # [..., Q, H, C // H]
        key: Tensor,  # [..., S, H, C // H]
        value: Tensor,  # [..., S, H, C // H]
        mask: Tensor,  # [..., S] (additive)
    ) -> Tensor:  # [..., Q, C]
        # Fused attention kernels need 4D inputs of shape [B, H, S, C // H]:
        batch = query.shape[:-3]
        query, key, value = (
            t.flatten(0, -4).transpose(1, 2) for t in (query, key, value)
        )
        out = F.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=mask.reshape(-1, 1, 1, mask.size(-1)).to(query.dtype),
            scale=1.0,
        )
        return self.out_lin(
            out.transpose(1, 2).flatten(-2).unflatten(0, batch)
        )


def additive_mask(keep: Tensor, dtype: torch.dtype) -> Tensor:
    """Turn a boolean keep mask into an additive attention mask."""
    return torch.zeros_like(keep, dtype=dtype).masked_fill(
        ~keep, torch.finfo(dtype).min
    )


class SeriesPhase(torch.nn.Module):
    """Per-series angles by which group attention rotates queries and keys.

    One angle per series, head and odd channel pair is read from the series'
    observed context patches.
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
            pair_speeds(channels // num_heads, theta).to(device),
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
        clock = time.float()[:, None] * self.speeds  # [N, C // H // 2]
        sums = u.transpose(-1, -2) @ torch.cat([clock.cos(), clock.sin()], -1)
        real, imag = sums.chunk(2, dim=-1)  # [..., H, C // H // 2]
        real, imag = 1 + real / count, -imag / count
        norm = real.square() + imag.square()
        inv = norm.clamp(min=torch.finfo(norm.dtype).tiny).rsqrt()
        cos, sin = torch.where(norm > 0, real * inv, 1.0), imag * inv
        return cos[..., 1::2], sin[..., 1::2]  # Only odd pairs are rotated.


class Chronos3Block(torch.nn.Module):
    """Time attention, group attention and a feed-forward network.

    Time attention runs within each series, and group attention across the
    series of a group at each position.
    """

    def __init__(
        self,
        channels: int,
        hidden_channels: int,
        num_heads: int,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        factory_kwargs: dict[str, Any] = {"device": device, "dtype": dtype}
        self.time_attn = Attention(channels, num_heads, **factory_kwargs)
        self.rope = RotaryEmbedding(
            channels=channels // num_heads,
            layout="split_half",
            theta=10_000,
            requires_grad=False,
            device=device,
        )
        self.group_attn = Attention(channels, num_heads, **factory_kwargs)
        self.series_phase = SeriesPhase(
            channels, num_heads, theta=10_000, **factory_kwargs
        )
        self.mlp_norm = RMSNorm(channels, eps=1e-6, **factory_kwargs)
        self.mlp = torch.nn.Sequential(
            Linear(channels, hidden_channels, False, **factory_kwargs),
            torch.nn.SiLU(),
            Linear(hidden_channels, channels, False, **factory_kwargs),
        )

    def forward(
        self,
        x: Tensor,  # [G, V, S, C]
        keep: Tensor,  # [G, V, S] (bool)
        pos: Tensor,  # [G, V, S]
        time_len: Tensor,  # [G, V]
        context: slice,  # The context patch positions.
        num_queries: int | None = None,  # Run only the last positions.
    ) -> Tensor:  # [G, V, S or num_queries, C]
        # Series phases read the block input in the last block:
        source, context_keep = x, keep[..., context]

        # Time attention over the positions of each series:
        query, key, value = self.time_attn.project(
            x, time_len[..., None], num_queries
        )
        query_pos = pos if num_queries is None else pos[..., -num_queries:]
        query, key = self.rope(query, query_pos), self.rope(key, pos)
        out = self.time_attn.attend(
            query, key, value, additive_mask(keep, query.dtype)
        )
        if num_queries is not None:
            x, keep = x[..., -num_queries:, :], keep[..., -num_queries:]
        x = x + out
        if num_queries is None:
            source = x

        # Group attention over the series of a group at each position:
        if x.size(1) == 1:  # Each series attends only to itself:
            attn = self.group_attn
            _, _, value = attn.qkv_lin(attn.norm(x)).chunk(3, dim=-1)
            x = x + attn.out_lin(value)
        else:
            cos, sin = self.series_phase(source[..., context, :], context_keep)
            cos, sin = (
                cos.unsqueeze(1),
                sin.unsqueeze(1),
            )  # [G, 1, V, H, C / 4]
            x = x.transpose(1, 2)  # [G, S, V, C]
            keep = keep.transpose(1, 2)
            group_len = keep.sum(-1, keepdim=True)
            query, key, value = self.group_attn.project(
                x, group_len.expand_as(keep)
            )
            # Prefix positions are not rotated:
            start = context.start if num_queries is None else 0
            cos, sin = cos.to(query.dtype), sin.to(query.dtype)
            turn_odd_(query[:, start:], cos, sin)
            turn_odd_(key[:, start:], cos, sin)
            out = self.group_attn.attend(
                query, key, value, additive_mask(keep, query.dtype)
            )
            x = (x + out).transpose(1, 2)

        return x + self.mlp(self.mlp_norm(x))
