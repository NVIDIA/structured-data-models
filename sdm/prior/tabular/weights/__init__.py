# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Random weight matrices for tabular priors."""

from sdm.prior.tabular.weights.base import WeightSampler
from sdm.prior.tabular.weights.normal import NormalWeightSampler

__all__ = [
    "WeightSampler",
    "NormalWeightSampler",
]
