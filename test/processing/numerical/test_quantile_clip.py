# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from sdm import TableTensor
from sdm.processing import ClipQuantiles
from sdm.testing import withCUDA


@withCUDA
def test_clip_quantiles_bounds_and_transform(device: torch.device) -> None:
    nan = float("nan")
    inf = float("inf")
    inp = torch.tensor(
        [
            [0.0, 10.0],
            [1.0, 20.0],
            [2.0, 30.0],
            [100.0, 40.0],
            [nan, nan],
            [-inf, -inf],
            [inf, inf],
        ],
        device=device,
    )

    transformed = ClipQuantiles(q_low=0.25, q_high=0.75).fit_transform(
        TableTensor.from_tensor(inp)
    )
    expected = inp.new_tensor(
        [
            [0.75, 17.5],
            [1.0, 20.0],
            [2.0, 30.0],
            [26.5, 32.5],
            [nan, nan],
            [0.75, 17.5],
            [26.5, 32.5],
        ]
    )
    torch.testing.assert_close(transformed.numerical, expected, equal_nan=True)


@withCUDA
def test_clip_quantiles_default_uses_min_max_bounds(
    device: torch.device,
) -> None:
    inp = torch.tensor(
        [[0.0, 5.0], [2.0, 7.0], [4.0, 9.0]],
        device=device,
    )

    processor = ClipQuantiles().fit(TableTensor.from_tensor(inp))

    assert torch.equal(
        processor.lower_bound,
        torch.tensor([[0.0, 5.0]], device=device),
    )
    assert torch.equal(
        processor.upper_bound,
        torch.tensor([[4.0, 9.0]], device=device),
    )
    transformed = processor.transform(TableTensor.from_tensor(inp)).numerical
    assert torch.equal(transformed, inp)


@withCUDA
def test_clip_quantiles_constant_columns_are_exact(
    device: torch.device,
) -> None:
    inp = torch.full((4, 2), 3.0, device=device)

    processor = ClipQuantiles(q_low=0.02, q_high=0.98).fit(
        TableTensor.from_tensor(inp)
    )

    assert torch.equal(
        processor.lower_bound, torch.full((1, 2), 3.0, device=device)
    )
    assert torch.equal(
        processor.upper_bound, torch.full((1, 2), 3.0, device=device)
    )
    transformed = processor.transform(TableTensor.from_tensor(inp)).numerical
    assert torch.equal(transformed, inp)


def test_clip_quantiles_rejects_invalid_quantiles() -> None:
    with pytest.raises(ValueError, match="q_low <= q_high"):
        ClipQuantiles(q_low=0.75, q_high=0.25)


@withCUDA
def test_clip_quantiles_fits_leading_batches_independently(
    device: torch.device,
) -> None:
    context = torch.tensor(
        [[[0.0], [2.0]], [[10.0], [20.0]]],
        device=device,
    )
    query = torch.tensor(
        [[[-1.0], [3.0]], [[5.0], [25.0]]],
        device=device,
    )

    processor = ClipQuantiles().fit(TableTensor.from_tensor(context))
    transformed = processor.transform(TableTensor.from_tensor(query)).numerical

    assert torch.equal(
        processor.lower_bound,
        torch.tensor([[[0.0]], [[10.0]]], device=device),
    )
    assert torch.equal(
        processor.upper_bound,
        torch.tensor([[[2.0]], [[20.0]]], device=device),
    )
    assert torch.equal(
        transformed,
        torch.tensor(
            [[[0.0], [2.0]], [[10.0], [20.0]]],
            device=device,
        ),
    )
