# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import math
from typing import Any

import torch
from torch import Tensor
from torch.nn import SiLU

from sdm.nn import ResidualMLP


class FrameEmbedding(ResidualMLP):
    """Embedding of the level, scale and recent spread of each series."""

    def __init__(
        self,
        channels: int,
        hidden_channels: int,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        factory_kwargs: dict[str, Any] = {"device": device, "dtype": dtype}
        super().__init__(
            in_channels=11,
            hidden_channels=hidden_channels,
            out_channels=channels,
            activation=SiLU(),
            **factory_kwargs,
        )

    def forward(  # ty: ignore[invalid-method-override]
        self,
        context: Tensor,  # [..., R]
        loc: Tensor,  # [..., 1]
        scale: Tensor,  # [..., 1]
    ) -> Tensor:  # [..., D]
        """The forward pass.

        Args:
            context: The context values with shape ``[..., R]``.
            loc: The location of each series with shape ``[..., 1]``.
            scale: The scale of each series with shape ``[..., 1]``.
        """
        shape = context.shape[:-1]
        x = context.flatten(0, -2).float()  # [B, R]
        loc, scale = loc.flatten(0, -2), scale.flatten(0, -2)  # [B, 1]

        degenerate = (scale < 1e-3).float()
        scale = scale.clamp(min=1e-3)
        features = [
            (loc / scale).asinh(),
            loc.sign() * loc.abs().log1p(),
            scale.log(),
            degenerate,
        ]

        length = x.size(-1)
        finite = x.isfinite()
        first = finite.int().argmax(-1).where(finite.any(-1), length)
        num_steps = (length - first).double()
        spreads = []
        for fraction in (1.0, 0.5, 0.25, 0.125):
            window = (num_steps * fraction).floor().long()
            width = min(length, math.ceil(fraction * length))
            values, observed = x[:, -width:], finite[:, -width:]
            from_end = torch.arange(width - 1, -1, -1, device=x.device)
            in_window = (from_end < window[:, None]) & observed
            count = in_window.sum(-1)
            mean = values.where(in_window, 0.0).sum(-1) / count.clamp(min=1)
            deviation = (values - mean[:, None]).where(in_window, 0.0)
            var = deviation.square().sum(-1) / count.clamp(min=1)
            enough = count >= 2
            ordered = values.where(in_window, torch.inf).sort(dim=-1).values
            last = (count - 1).clamp(min=0)
            if fraction < 1.0:
                spreads.append(var.sqrt().where(enough, 0.0))
            upper = _quantile(ordered, last, 0.75)
            lower = _quantile(ordered, last, 0.25)
            spreads.append((upper - lower).where(enough, 0.0))
        ratios = torch.stack(spreads, dim=-1) / scale.clamp(min=1e-12)
        features.append(ratios.clamp(min=1e-3).log())

        out = torch.cat(features, dim=-1).view(*shape, -1)  # [..., 11]
        return super().forward(out)


def _quantile(
    ordered: Tensor,  # [B, R]
    last: Tensor,  # [B]
    p: float,
) -> Tensor:  # [B]
    # Linear interpolation between the sorted values up to index ``last``:
    pos = p * last.float()
    lo = pos.floor().long()
    hi = (lo + 1).minimum(last)
    v_lo = ordered.gather(1, lo[:, None]).squeeze(1)
    v_hi = ordered.gather(1, hi[:, None]).squeeze(1)
    return v_lo + (v_hi - v_lo) * (pos - lo.float())
