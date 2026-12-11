# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import torch

from sdm import EnsembleTable, TableTensor
from sdm.processing import ZeroUnobserved
from sdm.testing import withCUDA


@withCUDA
def test_zero_unobserved(device: torch.device) -> None:
    # An observed target and a target without observations:
    target = torch.tensor(
        [[1.0, torch.nan], [torch.nan, torch.nan]],
        device=device,
    ).expand(2, -1, -1)

    processor = ZeroUnobserved()
    processor._target = EnsembleTable(
        groups=[TableTensor.from_tensor(target)],
        locations=[(0, 0), (0, 1)],
    )

    # Two estimators with two quantiles per target:
    out = target.new_tensor(
        [
            [[1.0, 2.0, 3.0, 4.0]],
            [[5.0, 6.0, 7.0, 8.0]],
        ]
    )
    expected = target.new_tensor(
        [
            [[1.0, 2.0, 0.0, 0.0]],
            [[5.0, 6.0, 0.0, 0.0]],
        ]
    )
    out = processor.transform(TableTensor.from_tensor(out)).numerical
    torch.testing.assert_close(out, expected)
