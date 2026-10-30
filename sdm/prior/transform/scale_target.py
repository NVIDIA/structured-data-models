# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import torch

from sdm import TableTensor
from sdm.prior.transform import PriorTransform
from sdm.prior.transform._scale import _clip_outliers, _standardize


class ScaleTarget(PriorTransform):
    """Clip the outliers of a numerical target and standardize it."""

    def __call__(
        self,
        x: TableTensor,
        y: TableTensor,
        *,
        generator: torch.Generator | None = None,
    ) -> tuple[TableTensor, TableTensor]:
        """Scale a regression target and keep a categorical target.

        Args:
            x: Feature table of shape ``[R, C]``.
            y: Target table of shape ``[R, 1]``.
            generator: Generator on the tables' device.
        """
        if y.numerical.size(-1) == 0:
            return x, y
        return x, y.replace_blocks(
            numerical=_standardize(_clip_outliers(y.numerical))
        )
