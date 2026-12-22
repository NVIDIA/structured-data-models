# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import torch

from sdm.processing.base import _TensorProcessor


class Cast(_TensorProcessor):
    """Cast numerical columns to a floating-point dtype.

    Args:
        dtype: The floating-point dtype of the numerical columns.
    """

    preserves_dtype = False
    requires_fit = False

    def __init__(self, dtype: torch.dtype) -> None:
        super().__init__()
        if not dtype.is_floating_point:
            raise ValueError(f"Expected a floating-point dtype (got {dtype})")
        self.dtype = dtype

    def _transform_values(
        self, x: torch.Tensor, state: tuple[()]
    ) -> torch.Tensor:
        dtype = self.dtype
        if x.device.type == "mps" and dtype == torch.float64:
            dtype = torch.float32  # MPS does not support float64.
        return x.to(dtype)

    def __repr__(self, *, indent: int = 0) -> str:
        return f"{' ' * indent}{self.__class__.__name__}({self.dtype})"
