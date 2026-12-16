# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import torch

from sdm import CategoricalTensor, StringTensor, TableTensor
from sdm.models.tabiclv2.recipe import default_recipe


def test_default_recipe_compacts_sparse_target_codes() -> None:
    target = TableTensor(
        categorical=CategoricalTensor(
            code=torch.tensor([[1], [3]], dtype=torch.int32).repeat(4, 1),
            categories=(
                StringTensor.from_list(["unused-a", "a", "unused-b", "b"]),
            ),
        ),
    )

    output = default_recipe().target.fit_transform(target)

    assert output.categorical.unique().sort().values.tolist() == [0, 1]
