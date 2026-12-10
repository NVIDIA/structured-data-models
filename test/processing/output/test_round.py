# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import torch

from sdm import EnsembleTable, TableTensor
from sdm.processing import RoundIntegers
from sdm.testing import withCUDA


@withCUDA
def test_round_integers(device: torch.device) -> None:
    # Two members of one example with targets: integers, fractional, missing.
    target = torch.tensor(
        [[1.0, 0.5, torch.nan], [2.0, 1.0, torch.nan]],
        device=device,
    ).expand(2, -1, -1)

    processor = RoundIntegers()
    processor._target = EnsembleTable(
        groups=[TableTensor.from_tensor(target)],
        locations=[(0, 0), (0, 1)],
    )

    out = target.new_tensor([[0.4, 1.6, 0.4, 1.6, 0.4, 1.6]]).expand(2, 1, -1)
    expected = target.new_tensor([[0.0, 2.0, 0.4, 1.6, 0.4, 1.6]])
    out = processor.transform(TableTensor.from_tensor(out)).numerical
    torch.testing.assert_close(out, expected.expand(2, 1, -1))
