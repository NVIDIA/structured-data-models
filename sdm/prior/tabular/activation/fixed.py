# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import torch
from torch import Tensor

from sdm.prior.tabular.activation import Activation


class TanhActivation(Activation):
    """Apply the hyperbolic tangent elementwise."""

    def forward(  # noqa: D102
        self,
        x: Tensor,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        return x.tanh()
