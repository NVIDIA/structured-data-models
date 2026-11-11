# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Hashable, Sequence

import torch
from torch import Tensor

from sdm.prior import Mixture
from sdm.prior.kumo.tabular.matrix import Matrix


class MixtureMatrix(Matrix, Mixture[Matrix]):
    r"""Picks one :class:`Matrix` per call from a weighted pool.

    Args:
        matrices: Weight samplers or weighted sampler pairs.
        correlated: Share selection probabilities within a correlated context.
        key: Key for shared probabilities; defaults to this mixture.
    """

    def __init__(
        self,
        matrices: Sequence[Matrix | tuple[Matrix, float]],
        correlated: bool = False,
        key: Hashable | None = None,
    ) -> None:
        Mixture.__init__(self, matrices, correlated, key)

    def sample(  # noqa: D102
        self,
        size: torch.Size | tuple[int, ...],
        dtype: torch.dtype,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        return self.pick(generator=generator).sample(
            size,
            dtype=dtype,
            generator=generator,
        )
