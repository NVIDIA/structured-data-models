# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import torch

from sdm import EnsembleTable, TableTensor
from sdm.processing import KeepFirstEstimatorAtZeroMinimum
from sdm.testing import withCUDA


@withCUDA
def test_keep_first_estimator_at_zero_minimum(device: torch.device) -> None:
    # Targets with minimum zero (and a missing value), and minimum one.
    target = torch.tensor(
        [[0.0, 1.0], [torch.nan, 2.0], [3.0, 1.0]],
        device=device,
    ).expand(2, -1, -1)

    processor = KeepFirstEstimatorAtZeroMinimum()
    processor._target = EnsembleTable(
        groups=[TableTensor.from_tensor(target)],
        locations=[(0, 0), (0, 1)],
    )

    # Two estimators with two quantiles per target:
    out = target.new_tensor(
        [
            [[1.0, 2.0, 1.0, 2.0]],
            [[3.0, 4.0, 3.0, 4.0]],
        ]
    )
    expected = target.new_tensor(
        [
            [[1.0, 2.0, 1.0, 2.0]],
            [[1.0, 2.0, 3.0, 4.0]],
        ]
    )
    out = processor.transform(TableTensor.from_tensor(out)).numerical
    torch.testing.assert_close(out, expected)
