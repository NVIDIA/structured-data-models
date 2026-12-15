# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: D205

from collections.abc import Callable
from typing import Any, Literal, NamedTuple

import torch
from torch import Tensor


class Rotation(NamedTuple):
    r"""Cosines and sines of rotary angles, applied by
    :class:`RotaryEmbedding` in place of positions.

    Both tensors have shape ``[..., S, H or 1, R]``, with the same number of
    dimensions as the rotated heads ``[..., S, H, C]``, where ``R`` is the
    number of rotated channel pairs. Per-head and data-dependent angles are
    expressed directly, *e.g.*, via :meth:`from_angle`.

    :class:`RotaryEmbedding` applies a rotation with fused multiply-adds, so
    results can differ from passing the positions it was computed from in
    the last bit.
    """

    cos: Tensor
    sin: Tensor

    @classmethod
    def from_angle(
        cls,
        angle: Tensor,  # [..., S, H or 1, R]
        dtype: torch.dtype | None = None,
    ) -> "Rotation":
        """Creates a rotation from angles in radians.

        Args:
            angle: Angles with shape ``[..., S, H or 1, R]``.
            dtype: The dtype of the result. Defaults to the dtype of
                ``angle``.
        """
        return cls(cos=angle.cos().to(dtype), sin=angle.sin().to(dtype))

    def apply(self, fn: Callable[[Tensor], Tensor]) -> "Rotation":
        """Applies ``fn`` to the cosines and sines, *e.g.*, to slice them."""
        return Rotation(cos=fn(self.cos), sin=fn(self.sin))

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

    Args:
        channels: The number of channels per attention head.
        layout: The channel pairing layout. ``"split_half"`` pairs the first
            half of the channels with the second half. ``"interleaved"`` pairs
            adjacent even and odd channels.
        theta: The base frequency used to initialize inverse frequencies.
        requires_grad: Whether inverse frequencies are learnable.
        partial_rotary_factor: The fraction of leading channels to which RoPE
            is applied.
        inv_freq: Explicit inverse frequencies with shape ``[R]``, *e.g.*, a
            subset of a longer frequency ladder. RoPE then applies to the
            leading ``2 * R`` channels, and ``theta`` and
            ``partial_rotary_factor`` are ignored.
        device: The device.
        dtype: The dtype.
    """

    def __init__(
        self,
        channels: int,
        layout: Literal["split_half", "interleaved"],
        theta: float = 100_000,
        requires_grad: bool = True,
        partial_rotary_factor: float = 1.0,
        inv_freq: Tensor | None = None,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        factory_kwargs: dict[str, Any] = {"device": device, "dtype": dtype}

        self.layout = layout
        self.channels = channels
        if inv_freq is None:
            self.rotary_channels = int(channels * partial_rotary_factor)
        else:
            self.rotary_channels = 2 * inv_freq.numel()

        if self.channels % 2 != 0:
            raise ValueError(f"'channels' must be even (got {self.channels})")
        if (
            self.rotary_channels < 2
            or self.rotary_channels > channels
            or self.rotary_channels % 2 != 0
        ):
            raise ValueError(
                f"'partial_rotary_factor' or 'inv_freq' must produce an even "
                f"number of rotated channels between "
                f"2 and {self.channels} (got {self.rotary_channels})"
            )

        if inv_freq is None:
            arange = torch.arange(0, self.rotary_channels, 2, **factory_kwargs)
            inv_freq = 1.0 / (theta ** (arange / self.rotary_channels))
        else:
            inv_freq = inv_freq.to(**factory_kwargs)
        self.inv_freq = torch.nn.Parameter(
            inv_freq,
            requires_grad=requires_grad,
        )

    def rotation(
        self,
        pos: Tensor,  # [..., S]
        dtype: torch.dtype | None = None,
    ) -> Rotation:  # [..., S, 1, R]
        """The rotation of positions, *e.g.*, to compute it once for several
        calls.

        Args:
            pos: Position indices with shape ``[..., S]``.
            dtype: The dtype of the rotation, *e.g.*, the dtype of the rotated
                heads. Defaults to :obj:`torch.float32`.
        """
        freq = pos.float().unsqueeze(-1) * self.inv_freq  # [..., S, R]
        freq = freq.unsqueeze(-2)  # [..., S, 1, R]
        return Rotation(cos=freq.cos().to(dtype), sin=freq.sin().to(dtype))

    def forward(
        self,
        x: Tensor,  # [..., S, H, C]
        pos: Tensor | Rotation | None = None,
    ) -> Tensor:  # [..., S, H, C]
        """The forward pass.

        Args:
            x: Tensor with shape ``[..., S, H, C]``.
                ``S`` is the query sequence length, ``H`` is the number of
                attention heads, and ``C`` is the channels per head.
            pos: Optional position indices with shape ``[..., S]``, or a
                precomputed :class:`Rotation` with shape
                ``[..., S, H or 1, R]``. Defaults to ``0, ..., S - 1``.

        Returns:
            Tensor with shape ``[..., S, H, C]``.
        """
        if x.size(-1) != self.channels:
            raise ValueError(
                f"Expected {self.channels} channels (got {x.size(-1)})"
            )
        if pos is None:
            pos = torch.arange(x.size(-3), device=x.device)
        if isinstance(pos, Tensor):
            if pos.dim() > x.dim() - 2 or pos.size(-1) != x.size(-3):
                raise ValueError(
                    f"Expected positions with shape [..., {x.size(-3)}] and "
                    f"at most {x.dim() - 2} dimensions (got "
                    f"{list(pos.size())})"
                )
            rotation = self.rotation(pos)
        else:
            if not torch.compiler.is_compiling():
                pos.check(x.size(), pairs=self.rotary_channels // 2)
            rotation = pos
        cos, sin = rotation.cos.to(x.dtype), rotation.sin.to(x.dtype)

        rotary = x[..., : self.rotary_channels]
        if self.layout == "interleaved":
            x1, x2 = rotary[..., 0::2], rotary[..., 1::2]
        else:
            assert self.layout == "split_half"
            x1, x2 = rotary.split(cos.size(-1), dim=-1)

        # Two roundings of the same rotation: rotations use fused
        # multiply-adds (as their Chronos-3 port), positions keep the rounding
        # that positional models and the fused RMSNorm kernel are validated
        # against:
        if isinstance(pos, Rotation):
            out1 = torch.addcmul(x1 * cos, x2, sin, value=-1)
            out2 = torch.addcmul(x2 * cos, x1, sin)
        else:
            out1 = x1 * cos - x2 * sin
            out2 = x2 * cos + x1 * sin

        rest = (
            []
            if self.rotary_channels == self.channels
            else [x[..., self.rotary_channels :]]
        )
        if self.layout == "interleaved":
            rotary = torch.stack((out1, out2), dim=-1).flatten(-2)
            return torch.cat([rotary, *rest], dim=-1) if rest else rotary
        assert self.layout == "split_half"
        return torch.cat([out1, out2, *rest], dim=-1)
