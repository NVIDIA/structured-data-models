# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import math
from collections.abc import Sequence
from typing import Literal

import torch
import torch.nn.functional as F
from torch import Tensor

from sdm import Stype, TableTensor
from sdm.processing import Processor


class MonotoneQuantiles(Processor):
    r"""Build non-crossing quantiles from raw model outputs.

    The median output is kept, and every other quantile is the median plus or
    minus a cumulative sum of softplus increments, each scaled by the width of
    its quantile gap.

    Args:
        levels: The quantile levels of consecutive numerical columns per
            target, including ``0.5``.
        spacing: ``"normal"`` scales increments by the gaps of standard
            normal quantiles divided by :math:`\log 2`, ``"linear"`` by the
            gaps of the levels times ``width_factor``.
        width_factor: The factor of linear gaps.
    """

    handles_stypes = (Stype.numerical,)
    requires_fit = False

    widths: Tensor

    def __init__(
        self,
        levels: Sequence[float],
        spacing: Literal["normal", "linear"] = "normal",
        width_factor: float = 1.0,
    ) -> None:
        super().__init__()
        self.levels = tuple(levels)
        self.spacing = spacing
        self.width_factor = width_factor
        self.median = self.levels.index(0.5)
        levels_ = torch.tensor(self.levels, dtype=torch.float64)
        if spacing == "normal":
            gaps = torch.special.ndtri(levels_).diff() / math.log(2.0)
        else:
            gaps = levels_.diff() * width_factor
        m = self.median
        widths = torch.cat([gaps[:m], gaps.new_zeros(1), gaps[m:]]).float()
        self.register_buffer("widths", widths, persistent=False)

    def _transform(self, table: TableTensor) -> TableTensor:
        m = self.median
        out = table.numerical.unflatten(-1, (-1, len(self.levels)))
        center = out[..., m : m + 1]
        steps = F.softplus(out) * self.widths.to(out.device)
        upper = center + steps[..., m + 1 :].cumsum(dim=-1)
        lower = center - steps[..., :m].flip(-1).cumsum(-1).flip(-1)
        out = torch.cat([lower, center, upper], dim=-1).flatten(-2)
        return table.replace_blocks(numerical=out)
