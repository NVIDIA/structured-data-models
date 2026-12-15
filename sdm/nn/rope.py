# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: D205

from typing import Any, Literal, NamedTuple

import torch
from torch import Tensor


class Rotation(NamedTuple):
    r"""Cosines and sines of rotary angles, computed by
    :class:`RotaryEmbedding` or directly, and applied by :class:`Rotary`.

    Both tensors have shape ``[..., S, H or 1, R]``, with the same number of
    dimensions as the rotated heads ``[..., S, H, C]``, where ``R`` is the
    number of rotated channel pairs. Per-head and data-dependent angles are
    expressed directly.
    """

    cos: Tensor
    sin: Tensor

    def check(
        self,
        size: torch.Size,  # [..., S, H, C]
        pairs: int | None = None,
    ) -> None:
        """Raises a :class:`ValueError` unless the rotation fits heads of
        shape ``size`` and ``pairs`` rotated channel pairs.

        Per-head rotations need the number of dimensions of the heads, so that
        a missing head dimension cannot broadcast over the sequence when
        ``H == S``.
        """
        cos = self.cos
        if (
            cos.size() != self.sin.size()
            or cos.dim() > len(size)
            or (cos.size(-2) != 1 and cos.dim() != len(size))
            or cos.size(-2) not in (1, size[-2])
            or cos.size(-3) not in (1, size[-3])
            or (pairs is not None and cos.size(-1) != pairs)
        ):
            raise ValueError(
                f"Expected a rotation with shape [..., {size[-3]} or 1, "
                f"{size[-2]} or 1, {pairs or 'R'}] for heads of shape "
                f"{list(size)} (got {list(cos.size())} and "
                f"{list(self.sin.size())})"
            )


class RotaryEmbedding(torch.nn.Module):
    r"""Rotary Positional Embedding (RoPE) from the `"RoFormer: Enhanced
    Transformer with Rotary Position Embedding"
    <https://arxiv.org/abs/2104.09864>`_ paper.

    Maps positions to the :class:`Rotation` that :class:`Rotary` applies to
    attention heads, so that one rotation can be shared by queries, keys and
    layers.

    Args:
        channels: The number of rotated channels per attention head. Rotating
            only some channels of each head (partial RoPE) amounts to fewer
            channels here.
        theta: The base frequency used to initialize inverse frequencies.
        requires_grad: Whether inverse frequencies are learnable.
        inv_freq: Explicit inverse frequencies with shape ``[R]``, *e.g.*, a
            subset of a longer frequency ladder. ``channels`` must then be
            ``2 * R``, and ``theta`` is ignored.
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

        if channels < 2 or channels % 2 != 0:
            raise ValueError(
                f"'channels' must be even and positive (got {channels})"
            )
        if inv_freq is None:
            arange = torch.arange(0, channels, 2, **factory_kwargs)
            inv_freq = 1.0 / (theta ** (arange / channels))
        elif 2 * inv_freq.numel() != channels:
            raise ValueError(
                f"'inv_freq' must have {channels // 2} frequencies "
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
        dtype: torch.dtype | None = None,
    ) -> Rotation:  # [..., S, 1, R]
        """The rotation of positions.

        Args:
            pos: Position indices with shape ``[..., S]``, or the sequence
                length ``S`` for positions ``0, ..., S - 1``.
            dtype: The dtype of the rotation, *e.g.*, the dtype of the rotated
                heads. Defaults to :obj:`torch.float32`.

        Returns:
            A :class:`Rotation` with shape ``[..., S, 1, R]``, where
            ``R = channels // 2``.
        """
        if isinstance(pos, int):
            pos = torch.arange(pos, device=self.inv_freq.device)
        freq = pos.float().unsqueeze(-1) * self.inv_freq  # [..., S, R]
        freq = freq.unsqueeze(-2)  # [..., S, 1, R]
        return Rotation(cos=freq.cos().to(dtype), sin=freq.sin().to(dtype))


class Rotary(torch.nn.Module):
    r"""Applies a :class:`Rotation` to attention heads, *e.g.*, as
    ``query_transform`` and ``key_transform`` of
    :class:`~sdm.nn.Attention`.

    Rotates the leading ``2 * R`` channels of each head, where ``R`` is the
    number of rotated channel pairs of the rotation, and passes the remaining
    channels through.

    Args:
        layout: The channel pairing layout. ``"split_half"`` pairs the first
            half of the rotated channels with the second half.
            ``"interleaved"`` pairs adjacent even and odd channels.
    """

    def __init__(self, layout: Literal["split_half", "interleaved"]) -> None:
        super().__init__()
        self.layout = layout

    def forward(
        self,
        x: Tensor,  # [..., S, H, C]
        rotation: Rotation,  # [..., S, H or 1, R]
    ) -> Tensor:  # [..., S, H, C]
        """The forward pass.

        Args:
            x: Tensor with shape ``[..., S, H, C]``.
                ``S`` is the sequence length, ``H`` is the number of
                attention heads, and ``C`` is the channels per head.
            rotation: The :class:`Rotation` with shape
                ``[..., S, H or 1, R]``, where ``2 * R <= C``.

        Returns:
            Tensor with shape ``[..., S, H, C]``.
        """
        if not torch.compiler.is_compiling():
            rotation.check(x.size())
            if 2 * rotation.cos.size(-1) > x.size(-1):
                raise ValueError(
                    f"Expected at most {x.size(-1) // 2} rotated channel "
                    f"pairs (got {rotation.cos.size(-1)})"
                )
        return _rotate(x, rotation, layout=self.layout)


def _rotate(
    x: Tensor,  # [..., S, H, C]
    rotation: Rotation,  # [..., S, H or 1, R]
    layout: Literal["split_half", "interleaved"],
) -> Tensor:  # [..., S, H, C]
    cos, sin = rotation.cos.to(x.dtype), rotation.sin.to(x.dtype)
    pairs = cos.size(-1)

    rotary, rest = x[..., : 2 * pairs], x[..., 2 * pairs :]
    if layout == "interleaved":
        x1, x2 = rotary[..., 0::2], rotary[..., 1::2]
    else:
        assert layout == "split_half"
        x1, x2 = rotary.split(pairs, dim=-1)

    # Fused multiply-adds (`value=1`) in both halves, so that every rotated
    # channel rounds alike:
    out1 = torch.addcmul(x1 * cos, x2, sin.neg())
    out2 = torch.addcmul(x2 * cos, x1, sin)

    if layout == "interleaved":
        rotary = torch.stack((out1, out2), dim=-1).flatten(-2)
        if rest.size(-1) == 0:
            return rotary
        return torch.cat((rotary, rest), dim=-1)
    return torch.cat((out1, out2, rest), dim=-1)
