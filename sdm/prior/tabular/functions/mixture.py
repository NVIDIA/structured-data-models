# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Hashable, Sequence

import torch
from torch import Tensor

from sdm.prior import Mixture
from sdm.prior.tabular.functions import RandomFunction


class MixtureFunction(RandomFunction):
    """Pick one random function per call from a weighted pool.

    Args:
        fns: Functions or ``(function, weight)`` pairs. Bare functions have
            weight one.
        correlated: Share selection probabilities within a correlation context.
        key: Key for shared selection probabilities. Defaults to this mixture's
            identity.
    """

    def __init__(
        self,
        fns: Sequence[RandomFunction | tuple[RandomFunction, float]],
        correlated: bool = True,
        key: Hashable | None = None,
    ) -> None:
        self.mixture = Mixture(items=fns, correlated=correlated, key=key)

    def forward(  # noqa: D102
        self,
        x: Tensor,
        out_channels: int,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        return self.mixture.pick(generator=generator).forward(
            x=x,
            out_channels=out_channels,
            generator=generator,
        )
