# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import math
from contextvars import ContextVar
from typing import cast

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.nn import Linear, Module, ModuleList, Parameter, Sequential, SiLU

from sdm.nn import QueryScaling, RMSNorm, TransformerBlock

_HEAD_DIM = 64
_ANGLES: ContextVar[tuple[Tensor, Tensor] | None] = ContextVar(
    "chronos3_angles", default=None
)


class _RoPE(Module):
    angles: tuple[Tensor, Tensor] | None = None

    def forward(self, x: Tensor, pos: Tensor) -> Tensor:
        angles = (
            self.angles if torch.compiler.is_compiling() else _ANGLES.get()
        )
        assert angles is not None
        cos, sin = (table[pos].to(x.dtype) for table in angles)
        a, b = x.chunk(2, dim=-1)
        return torch.cat((a * cos - b * sin, b * cos + a * sin), dim=-1)


class _RotaryNorm(Module):
    def __init__(self, rope: _RoPE, device: torch.device | str | None) -> None:
        super().__init__()
        self.norm = RMSNorm(_HEAD_DIM, eps=1e-6, device=device)
        self.rope = rope

    def forward(self, x: Tensor, pos: Tensor | None = None) -> Tensor:
        x = self.norm(x)
        return x if pos is None else self.rope(x, pos)


class _LengthScale(QueryScaling):
    def __init__(
        self, num_heads: int, reference: int, device: torch.device | str | None
    ) -> None:
        super().__init__()
        self.gain = Parameter(torch.ones(num_heads, device=device))
        self.reference = reference

    def forward(self, query: Tensor, *, key_len: Tensor | int) -> Tensor:
        assert isinstance(key_len, Tensor)
        length = key_len.clamp_min(1).float() / self.reference
        scale = 1 + length.log() / math.log(self.reference)
        return query * (scale.unsqueeze(-1) * self.gain).to(
            query.dtype
        ).unsqueeze(-1)


class _TransformerBlock(TransformerBlock):
    def __init__(
        self,
        channels: int,
        num_heads: int,
        reference_length: int,
        mlp: Module | None,
        device: torch.device | str | None,
    ) -> None:
        rope = _RoPE()
        norm = RMSNorm(channels, eps=1e-6, device=device)
        super().__init__(
            channels=channels,
            num_query_heads=num_heads,
            mlp=mlp,
            query_norm=norm,
            key_value_norm=norm,
            query_transform=_RotaryNorm(rope, device),
            key_transform=_RotaryNorm(rope, device),
            query_scaling=_LengthScale(num_heads, reference_length, device),
            scale=1.0,
            bias=False,
            device=device,
            head_dim=_HEAD_DIM,
        )
        self.rope = rope

    def _rotated_forward(
        self,
        query: Tensor,
        attn_mask: Tensor,
        key_len: Tensor,
        query_pos: Tensor,
        angles: tuple[Tensor, Tensor],
        key_value: Tensor | None = None,
        key_pos: Tensor | None = None,
    ) -> Tensor:
        # Eager calls bind angles locally to the execution context. During
        # compilation Dynamo captures the tensors and restores the attribute.
        compiling = torch.compiler.is_compiling()
        token = None
        if compiling:
            previous = self.rope.angles
            self.rope.angles = angles
        else:
            token = _ANGLES.set(angles)
        try:
            return self(
                query=query,
                key_value=key_value,
                attn_mask=attn_mask,
                query_pos=query_pos,
                key_pos=key_pos,
                query_scale_key_len=key_len,
                batch_size_limit="auto",
            )
        finally:
            if token is None:
                self.rope.angles = previous
            else:
                _ANGLES.reset(token)

    def peak_bytes_per_example(
        self,
        element_size: int,
        query_length: int,
        key_value_length: int | None = None,
    ) -> int:
        length = max(query_length, key_value_length or 0)
        factor = 7 if self.mlp is None else 10
        return factor * length * element_size * self.attn.q_dim


class _Block(Module):
    def __init__(
        self,
        channels: int,
        num_heads: int,
        hidden_channels: int,
        device: torch.device | str | None,
    ) -> None:
        super().__init__()
        mlp = Sequential(
            RMSNorm(channels, eps=1e-6, device=device),
            Linear(channels, hidden_channels, bias=False, device=device),
            SiLU(),
            Linear(hidden_channels, channels, bias=False, device=device),
        )
        self.time = _TransformerBlock(
            channels=channels,
            num_heads=num_heads,
            reference_length=129,
            mlp=None,
            device=device,
        )
        self.group = _TransformerBlock(
            channels=channels,
            num_heads=num_heads,
            reference_length=16,
            mlp=mlp,
            device=device,
        )
        self.signal = Parameter(
            torch.zeros(num_heads, channels, device=device)
        )

    def _series_phase(
        self,
        x: Tensor,  # [..., C, N_context, D]
        keep: Tensor,  # [..., C, N_context]
        clock: Tensor,
    ) -> tuple[Tensor, Tensor]:
        with torch.autocast(device_type=x.device.type, enabled=False):
            x = x.float()
            signal = (x @ self.signal.float().T) * (
                x.square().mean(-1, keepdim=True) + 1e-6
            ).rsqrt()
            signal = signal.masked_fill(~keep.unsqueeze(-1), 0.0)
            count = keep.sum(-1, keepdim=True).clamp_min(1).unsqueeze(-1)
            real, imag = ((signal.transpose(-2, -1) @ clock) / count).chunk(
                2, dim=-1
            )
            real, imag = 1 + real, -imag
            magnitude = real.square() + imag.square()
            inv = magnitude.clamp_min(
                torch.finfo(magnitude.dtype).tiny
            ).rsqrt()
            turned = torch.arange(real.size(-1), device=x.device) % 2 == 1
            cos = torch.where(turned & (magnitude > 0), real * inv, 1.0)
            sin = torch.where(turned, imag * inv, 0.0)
        cos = F.pad(cos.flatten(0, -3), (0, 0, 0, 0, 1, 0), value=1)
        sin = F.pad(sin.flatten(0, -3), (0, 0, 0, 0, 1, 0))
        return cos, sin


class _Encoder(Module):
    def __init__(
        self,
        channels: int,
        num_layers: int,
        num_heads: int,
        hidden_channels: int,
        device: torch.device | str | None,
    ) -> None:
        super().__init__()
        self.blocks = ModuleList(
            _Block(channels, num_heads, hidden_channels, device)
            for _ in range(num_layers)
        )
        self.norm = RMSNorm(channels, eps=1e-6, device=device)

    def forward(
        self,
        x: Tensor,  # [..., C, 3 + N_context + N_query, D]
        keep: Tensor,  # [..., C, 3 + N_context + N_query]
        num_patches: int,
    ) -> Tensor:
        # The three prefix tokens share a position before the group's history.
        # Only the even rotary pairs are used for time; group attention uses
        # the odd pairs and leaves the prefix tokens unrotated.
        history = keep[..., 3 : -num_patches - 1]
        positions = torch.arange(keep.size(-1) - 3, device=x.device)
        first = torch.where(
            history, positions[: history.size(-1)], history.size(-1)
        )
        anchor = (
            first.amin(dim=(-2, -1), keepdim=True).clamp_max(
                history.size(-1) - 1
            )
            - 1
        )
        positions = positions.expand(*anchor.shape[:-1], -1)
        positions = torch.cat(
            (anchor.expand(*anchor.shape[:-1], 3), positions), -1
        )
        pairs = torch.arange(0, _HEAD_DIM, 2, device=x.device).float()
        speeds = 10_000 ** (-pairs / _HEAD_DIM)
        # Position -1 has index zero in the shared time-rotation table.
        positions = positions + 1
        time_positions = torch.arange(-1, keep.size(-1) - 3, device=x.device)
        phase = time_positions[:, None, None] * speeds.masked_fill(
            pairs % 4 != 0, 0
        )
        time_angles = phase.cos(), phase.sin()
        clock = torch.arange(history.size(-1), device=x.device) - history.size(
            -1
        )
        clock = clock[:, None] * speeds
        clock = torch.cat((clock.cos(), clock.sin()), dim=-1)

        time_keep = keep[..., None, None, :]
        time_count = keep[..., :-num_patches].sum(-1, keepdim=True)
        group_count = keep.sum(-2).unsqueeze(-1)
        group_keep = None
        group_positions = None
        if x.size(-3) > 1:
            # Keep the reference's finite mask at fully masked history
            # positions. Their states are excluded as keys by later layers.
            group_keep = (~keep.transpose(-2, -1)[..., None, None, :]).to(
                x.dtype
            )
            group_keep = group_keep * torch.finfo(x.dtype).min
            series = (
                torch.arange(
                    math.prod(history.shape[:-1]), device=x.device
                ).view(history.shape[:-1])
                + 1
            )
            prefix = torch.arange(x.size(-2), device=x.device)[:, None] < 3
            # Each token carries its global series index through chunking.
            # Index zero is the identity rotation for prefix tokens.
            group_positions = series.unsqueeze(-2).masked_fill(prefix, 0)

        for index, module in enumerate(self.blocks):
            block = cast(_Block, module)
            last = index == len(self.blocks) - 1
            source = x
            x = block.time._rotated_forward(
                query=x[..., -num_patches:, :] if last else x,
                key_value=x if last else None,
                attn_mask=time_keep,
                key_len=time_count,
                query_pos=positions[..., -num_patches:] if last else positions,
                key_pos=positions if last else None,
                angles=time_angles,
            )

            num_positions = x.size(-2)
            x = x.transpose(-3, -2)
            if group_positions is None:
                x = block.group(
                    query=x,
                    query_scale_key_len=group_count[..., -num_positions:, :],
                    batch_size_limit="auto",
                )
            else:
                assert group_keep is not None
                source = source if last else x.transpose(-3, -2)
                angles = block._series_phase(
                    source[..., 3 : -num_patches - 1, :], history, clock
                )
                x = block.group._rotated_forward(
                    query=x,
                    attn_mask=group_keep[..., -num_positions:, :, :, :],
                    key_len=group_count[..., -num_positions:, :],
                    query_pos=group_positions[..., -num_positions:, :],
                    angles=angles,
                )
            x = x.transpose(-3, -2)
        return self.norm(x)
