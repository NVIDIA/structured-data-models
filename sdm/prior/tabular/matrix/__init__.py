# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Random weight matrices for tabular priors."""

from sdm.prior.tabular.matrix.base import Matrix
from sdm.prior.tabular.matrix.gaussian import GaussianMatrix
from sdm.prior.tabular.matrix.power_law import PowerLawMatrix
from sdm.prior.tabular.matrix.singular import SingularValuesMatrix
from sdm.prior.tabular.matrix.kernel import KernelMatrix
from sdm.prior.tabular.matrix.activation import ActivationMatrix
from sdm.prior.tabular.matrix.mixture import MixtureMatrix

__all__ = [
    "Matrix",
    "GaussianMatrix",
    "PowerLawMatrix",
    "SingularValuesMatrix",
    "KernelMatrix",
    "ActivationMatrix",
    "MixtureMatrix",
]
