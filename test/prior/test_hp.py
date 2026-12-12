# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from sdm.prior import LogUniformInt, UniformInt


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize(
    "distribution",
    [
        UniformInt(13, 20),
        UniformInt(2**24 + 1, 2**24 + 4),
        LogUniformInt(13, 20),
        LogUniformInt(13, 13),
    ],
)
def test_integer_transform_endpoints(
    distribution: UniformInt | LogUniformInt, dtype: torch.dtype
) -> None:
    x = torch.tensor([0.0, 1.0], dtype=dtype)
    expected = torch.tensor([distribution.low, distribution.high])

    torch.testing.assert_close(distribution.transform(x), expected)
