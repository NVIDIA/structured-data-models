# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from torch import Tensor

from sdm import Stype, TableTensor
from sdm.processing import InvertibleMixin
from sdm.processing.base import _TensorProcessor


class Identity(_TensorProcessor, InvertibleMixin):
    r"""Return inputs unchanged."""

    handles_stypes = tuple(Stype)
    requires_fit = False

    def _transform(self, table: TableTensor) -> TableTensor:
        return table

    def _transform_values(self, x: Tensor, state: tuple[()]) -> Tensor:
        return x

    def _inverse_transform(self, table: TableTensor) -> TableTensor:
        return table
