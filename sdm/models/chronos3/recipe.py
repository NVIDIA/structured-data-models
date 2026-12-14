# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import sdm.processing as sp
from sdm.models.chronos3.head import QUANTILES


def default_recipe() -> sp.Recipe:  # noqa: D103
    return sp.Recipe(
        features=sp.Choice(
            sp.Identity(),
            sp.FlipSign(probability=1.0),
            method="round_robin",
        ),
        target=sp.Choice(
            sp.Identity(),
            sp.FlipSign(probability=1.0),
            method="round_robin",
        ),
        output=sp.Sequential(
            sp.SortQuantiles(num_quantiles=len(QUANTILES)),
            sp.KeepFirstEstimatorAtZeroMinimum(),
            sp.AverageEstimators(),
            sp.ClipNonnegative(),
            sp.RoundIntegers(),
            sp.ZeroUnobserved(),
        ),
    )
