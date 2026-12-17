# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: D205

from typing import Any, Literal

import torch
from torch import Tensor
from torch.nn import Sequential


class RotaryEmbedding(torch.nn.Module):
    r"""Rotary Positional Embedding (RoPE) from the `"RoFormer: Enhanced
    Transformer with Rotary Position Embedding"
    <https://arxiv.org/abs/2104.09864>`_ paper.

    Args:
        channels: The number of rotated channels per attention head.
        theta: The base frequency used to initialize inverse frequencies.
        requires_grad: Whether inverse frequencies are learnable.
        inv_freq: Inverse frequencies with shape ``[channels // 2]``. If
            given, ``theta`` is ignored.
        device: The device.
        dtype: The dtype.
    """

    def __init__(
        self,
        channels: int,
        theta: float = 100_000,
        requires_grad: bool = True,
        inv_freq: Tensor | None = None,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        factory_kwargs: dict[str, Any] = {"device": device, "dtype": dtype}

        if channels % 2 != 0:
            raise ValueError(f"'channels' must be even (got {channels})")

        if inv_freq is None:
            arange = torch.arange(0, channels, 2, **factory_kwargs)
            inv_freq = 1.0 / (theta ** (arange / channels))
        elif 2 * inv_freq.numel() != channels:
            raise ValueError(
                f"'inv_freq' must have {channels // 2} values "
                f"(got {inv_freq.numel()})"
            )
        else:
            inv_freq = inv_freq.to(**factory_kwargs)

        self.channels = channels
        self.inv_freq = torch.nn.Parameter(
            inv_freq,
            requires_grad=requires_grad,
        )

    def forward(
        self,
        pos: Tensor | int,  # [..., S]
    ) -> tuple[Tensor, Tensor]:  # [..., S, 1, P]
        """The forward pass.

        Args:
            pos: Position indices with shape ``[..., S]``, or the sequence
                length ``S`` for positions ``0, ..., S - 1``.

        Returns:
            Cosines and sines of the rotation angles, each with shape
            ``[..., S, 1, P]``, where ``P = channels // 2``.
        """
        if isinstance(pos, int):
            pos = torch.arange(pos, device=self.inv_freq.device)
        freq = pos.float().unsqueeze(-1) * self.inv_freq  # [..., S, P]
        freq = freq.unsqueeze(-2)  # [..., S, 1, P]
        return freq.cos(), freq.sin()


class PlanarRotation(torch.nn.Module):
    r"""Rotates pairs of channels of attention heads in their planes, *e.g.*,
    as ``query_transform`` and ``key_transform`` of
    :class:`~sdm.nn.Attention` with rotary embeddings.

    The rotation is given by the cosines and sines of its angles, *e.g.*,
    from :class:`RotaryEmbedding`. It rotates the leading ``2 * P`` channels
    of each head, where ``P`` is the number of angles, and passes the
    remaining channels through.

    Args:
        layout: The channel pairing layout. ``"split_half"`` pairs the first
            half of the rotated channels with the second half.
            ``"interleaved"`` pairs adjacent even and odd channels.
    """

    def __init__(
        self,
        layout: Literal["split_half", "interleaved"] = "split_half",
    ) -> None:
        super().__init__()
        self.layout = layout

    def forward(
        self,
        x: Tensor,  # [..., S, H, C]
        rotation: tuple[Tensor, Tensor],  # [..., S, H or 1, P]
    ) -> Tensor:  # [..., S, H, C]
        """The forward pass.

        Args:
            x: Tensor with shape ``[..., S, H, C]``.
                ``S`` is the sequence length, ``H`` is the number of
                attention heads, and ``C`` is the channels per head.
            rotation: Cosines and sines of the rotation angles, each with
                shape ``[..., S, H or 1, P]``, where ``2 * P <= C``.
                Per-head rotations have all dimensions of ``x``.

        Returns:
            Tensor with shape ``[..., S, H, C]``.
        """
        return self.rotate(x, rotation, layout=self.layout)

    @staticmethod
    def rotate(
        x: Tensor,  # [..., S, H, C]
        rotation: tuple[Tensor, Tensor],  # [..., S, H or 1, P]
        layout: Literal["split_half", "interleaved"] = "split_half",
    ) -> Tensor:  # [..., S, H, C]
        """Rotate pairs of channels of attention heads.

        Args:
            x: Tensor with shape ``[..., S, H, C]``.
                ``S`` is the sequence length, ``H`` is the number of
                attention heads, and ``C`` is the channels per head.
            rotation: Cosines and sines of the rotation angles, each with
                shape ``[..., S, H or 1, P]``, where ``2 * P <= C``.
                Per-head rotations have all dimensions of ``x``.
            layout: The channel pairing layout, as in
                :class:`PlanarRotation`.

        Returns:
            Tensor with shape ``[..., S, H, C]``.
        """
        cos, sin = rotation
        # Without all dimensions of `x`, a per-head rotation could broadcast
        # its sequence axis over the heads:
        if (
            not torch.compiler.is_compiling()
            and cos.size(-2) != 1
            and cos.dim() != x.dim()
        ):
            raise ValueError(
                f"Expected a per-head rotation with {x.dim()} dimensions "
                f"(got shape {list(cos.size())})"
            )

        cos, sin = cos.to(x.dtype), sin.to(x.dtype)
        pairs = cos.size(-1)

        rotary, rest = x[..., : 2 * pairs], x[..., 2 * pairs :]
        if layout == "interleaved":
            x1, x2 = rotary[..., 0::2], rotary[..., 1::2]
        else:
            assert layout == "split_half"
            x1, x2 = rotary.split(pairs, dim=-1)

        out1 = x1 * cos - x2 * sin
        out2 = x2 * cos + x1 * sin

        if layout == "interleaved":
            rotary = torch.stack((out1, out2), dim=-1).flatten(-2)
        else:
            assert layout == "split_half"
            rotary = torch.cat((out1, out2), dim=-1)

        if rest.size(-1) == 0:
            return rotary
        return torch.cat((rotary, rest), dim=-1)


class _RotationSequential(Sequential):
    def forward(
        self,
        input: Tensor,  # noqa: A002
        rotation: tuple[Tensor, Tensor] | None = None,
    ) -> Tensor:
        x = input
        for module in self:
            if isinstance(module, PlanarRotation):
                assert rotation is not None
                x = module(x, rotation=rotation)
            else:
                x = module(x)
        return x
