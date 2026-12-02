# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from torch import Tensor

from sdm import Stype, TableTensor
from sdm.processing import InvertibleMixin, Processor
from sdm.processing.base import TensorOp


class Identity(Processor, InvertibleMixin):
    r"""Return inputs unchanged."""

    handles_stypes = tuple(Stype)
    requires_fit = False

    def _transform(self, table: TableTensor) -> TableTensor:
        return table

    def _tensor_op(self) -> TensorOp:
        return TensorOp(_identity)

    def _inverse_transform(self, table: TableTensor) -> TableTensor:
        return table


def _identity(x: Tensor) -> Tensor:
    return x
