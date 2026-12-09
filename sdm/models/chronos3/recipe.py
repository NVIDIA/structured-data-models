# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from sdm import Recipe
from sdm.processing import AverageEstimators


def default_recipe() -> Recipe:  # noqa: D103
    return Recipe(output=AverageEstimators())
