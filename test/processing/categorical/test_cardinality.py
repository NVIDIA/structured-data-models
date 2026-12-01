# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import torch

from sdm import TableTensor
from sdm.processing import DropHighCardinalityColumns
from sdm.testing import withCUDA


@withCUDA
def test_drop_high_cardinality_columns(device: torch.device) -> None:
    table = TableTensor.from_columns(
        data={
            "low": ["a", "b", "a", None, "b", "a"],
            "high": ["a", "b", "c", "a", None, "c"],
            "missing": [None] * 6,
        },
        stypes=dict.fromkeys(["low", "high", "missing"], "categorical"),
        device=device,
    )
    processor = DropHighCardinalityColumns(threshold=3)
    assert str(processor) == "DropHighCardinalityColumns(threshold=3)"
    output = processor.fit_transform(table)
    assert output.equal(table.drop_columns("high"))
