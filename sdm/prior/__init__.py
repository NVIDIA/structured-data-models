# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Synthetic priors for structured prediction tasks."""

from sdm.prior.base import Prior
from sdm.prior.random import RandomPrior


__all__ = [
    "Prior",
    "RandomPrior",
]
