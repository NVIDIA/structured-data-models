# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import math

import torch
from torch import Tensor

from sdm import TableTensor
from sdm.prior.transform import PriorTransform
from sdm.prior.transform._scale import _standardize


def _log_uniform(
    size: tuple[int, ...],
    low: float,
    high: float,
    device: torch.device,
    dtype: torch.dtype,
    generator: torch.Generator | None,
) -> Tensor:
    log_low = math.log(low)
    log_high = math.log(high)
    u = torch.rand(size, device=device, generator=generator, dtype=dtype)
    return torch.exp(u * (log_high - log_low) + log_low)


def _heavy_tail_warp(
    x: Tensor,
    generator: torch.Generator | None = None,
    col_prob: float = 0.4,
    clip: float = 100.0,
) -> Tensor:
    r"""Warp standardized columns to increase skewness and kurtosis.

    Each column is independently selected with probability ``col_prob``
    and transformed with either an asymmetric signed power map (skew)
    or a signed exponential map (heavy tails).
    """
    if col_prob <= 0.0:
        return x

    num_cols = x.size(-1)
    if num_cols == 0:
        return x

    device, dtype = x.device, x.dtype

    warp_mask = (
        torch.rand(
            num_cols,
            device=device,
            generator=generator,
        )
        < col_prob
    )
    if not warp_mask.any():
        return x

    mask = warp_mask.view(*([1] * (x.dim() - 1)), num_cols)

    p_pos = _log_uniform(
        (num_cols,),
        low=0.05,
        high=5.0,
        device=device,
        dtype=dtype,
        generator=generator,
    )
    p_neg = _log_uniform(
        (num_cols,),
        low=0.05,
        high=5.0,
        device=device,
        dtype=dtype,
        generator=generator,
    )
    p_pos = p_pos.view(*([1] * (x.dim() - 1)), num_cols)
    p_neg = p_neg.view(*([1] * (x.dim() - 1)), num_cols)
    pos = x >= 0
    power_warp = torch.where(
        condition=pos,
        input=x.abs().pow(p_pos),
        other=-x.abs().pow(p_neg),
    )

    scale = _log_uniform(
        (num_cols,),
        low=0.3,
        high=2.0,
        device=device,
        dtype=dtype,
        generator=generator,
    )
    scale = scale.view(*([1] * (x.dim() - 1)), num_cols)
    exp_warp = x.sign() * torch.expm1(x.abs() * scale)

    kind = torch.randint(
        low=0,
        high=2,
        size=(num_cols,),
        device=device,
        generator=generator,
    ).bool()
    kind = kind.view(*([1] * (x.dim() - 1)), num_cols)
    warped = torch.where(kind, exp_warp, power_warp).clamp(-clip, clip)

    return torch.where(mask, warped, x).clamp(-clip, clip)


class WarpTargetTails(PriorTransform):
    """Standardize a numerical target and add skew or heavier tails.

    The target receives an asymmetric signed power map or a signed
    exponential map, then is clipped to ``[-100, 100]``. The transformed
    target is not standardized again.
    """

    def _apply(
        self, values: Tensor, generator: torch.Generator | None
    ) -> Tensor:
        return _heavy_tail_warp(
            _standardize(values),
            generator=generator,
            col_prob=1.0,
        )

    def __call__(
        self,
        x: TableTensor,
        y: TableTensor,
        *,
        generator: torch.Generator | None = None,
    ) -> tuple[TableTensor, TableTensor]:
        """Warp a regression target and keep a categorical target.

        Args:
            x: Feature table of shape ``[R, C]``.
            y: Target table of shape ``[R, 1]``.
            generator: Generator on the tables' device.
        """
        if y.numerical.size(-1) == 0:
            return x, y
        return x, y.replace_blocks(
            numerical=self._apply(y.numerical, generator)
        )
