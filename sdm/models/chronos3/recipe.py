# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import sdm.processing as sp


def default_recipe(num_quantiles: int) -> sp.Recipe:  # noqa: D103
    return sp.Recipe(
        # Negate every second estimator for symmetric averaging:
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
            sp.SortQuantiles(num_quantiles=num_quantiles),
            sp.KeepFirstAtZeroMinimum(),
            sp.AverageEstimators(),
            sp.ClipNonnegative(),
            sp.RoundIntegers(),
        ),
    )
