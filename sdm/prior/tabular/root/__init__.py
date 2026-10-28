# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Root-value samplers for tabular priors."""

from sdm.prior.tabular.root.base import RootSampler
from sdm.prior.tabular.root.normal import NormalRootSampler

__all__ = ["RootSampler", "NormalRootSampler"]
