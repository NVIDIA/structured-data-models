# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from abc import ABC, abstractmethod

import torch
from torch import Tensor


class Activation(ABC):
    """Base class for activations."""

    @abstractmethod
    def forward(
        self,
        x: Tensor,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        """Apply the activation to ``x``.

        Args:
            x: Input values with shape ``[R, H]`` for rows and channels.
            generator: Pseudorandom generator.
        """
        ...
