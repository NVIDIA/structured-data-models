# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tabular prior activation components."""

from sdm.prior.tabular.activation.base import Activation
from sdm.prior.tabular.activation.fixed import TanhActivation
from sdm.prior.tabular.activation.random_affine import RandomAffineActivation

__all__ = [
    "Activation",
    "TanhActivation",
    "RandomAffineActivation",
]
