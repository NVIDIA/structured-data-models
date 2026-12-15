# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import torch

from sdm import CategoricalTensor, StringTensor, TableTensor
from sdm.processing import Identity


def test_identity_preserves_all_table_blocks() -> None:
    table = TableTensor(
        numerical=torch.tensor([[1.0], [2.0]]),
        categorical=CategoricalTensor(
            code=torch.tensor([[0], [1]], dtype=torch.int32),
            categories=(StringTensor.from_list(["a", "b"]),),
        ),
    )
    processor = Identity()

    assert processor.transform(table) is table
    assert processor.inverse_transform(table) is table
    assert processor(table) is table
