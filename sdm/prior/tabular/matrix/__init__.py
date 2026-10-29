# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Random matrices for tabular priors."""

from sdm.prior.tabular.matrix.base import RandomMatrix
from sdm.prior.tabular.matrix.gaussian import RandomGaussianMatrix

__all__ = [
    "RandomMatrix",
    "RandomGaussianMatrix",
]
