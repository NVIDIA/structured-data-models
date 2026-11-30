# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import torch
from torch import Tensor

from sdm import Stype, TableTensor
from sdm.processing import Processor
from sdm.processing.base import TensorTransform


class Cast(Processor):
    """Cast numerical columns to a floating-point dtype.

    Args:
        dtype: The floating-point dtype of the numerical columns.
    """

    handles_stypes = (Stype.numerical,)
    requires_fit = False

    def __init__(self, dtype: torch.dtype) -> None:
        super().__init__()
        if not dtype.is_floating_point:
            raise ValueError(f"Expected a floating-point dtype (got {dtype})")
        self.dtype = dtype

    def _transform(self, table: TableTensor) -> TableTensor:
        return table.replace_blocks(
            numerical=_cast(table.numerical, self.dtype)
        )

    def _tensor_transform(self) -> TensorTransform:
        return TensorTransform(_cast, (self.dtype,))

    def __repr__(self, *, indent: int = 0) -> str:
        return f"{' ' * indent}{self.__class__.__name__}({self.dtype})"


def _cast(x: Tensor, dtype: torch.dtype) -> Tensor:
    if x.device.type == "mps" and dtype == torch.float64:
        dtype = torch.float32  # MPS does not support float64.
    return x.to(dtype)
