# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from sdm.prior import LogUniformInt, Mixture
from sdm.prior.tabular.converter import (
    IdentityConverter,
    NearestNeighborConverter,
)


@pytest.mark.parametrize("nested", [False, True])
def test_identity_converter(nested: bool) -> None:
    expected = torch.arange(32, dtype=torch.float32).reshape(2, 2, 8)
    slices = expected.unsqueeze(1)
    if nested:
        slices = torch.nested.as_nested_tensor(
            list(slices.unbind()), layout=torch.jagged
        )

    values, feedback = IdentityConverter().forward(slices)

    torch.testing.assert_close(values, expected)
    for actual, original in zip(feedback.unbind(), slices.unbind()):
        torch.testing.assert_close(actual, original)


@pytest.mark.parametrize("nested", [False, True], ids=["dense", "ragged"])
def test_nearest_neighbor_converter(nested: bool) -> None:
    cardinalities = (2, 3) if nested else (3, 3)
    columns = [
        torch.arange(k * 16, dtype=torch.float32).reshape(k, 2, 8)
        for k in cardinalities
    ]
    slices = (
        torch.nested.as_nested_tensor(columns, layout=torch.jagged)
        if nested
        else torch.stack(columns)
    )
    values, feedback = NearestNeighborConverter(p=2.0).forward(
        slices, generator=torch.Generator()
    )

    generator = torch.Generator()
    use_full_slice = Mixture(
        items=[False, True],
        correlated=True,
        key="CategoricalConverter.use_full_slice",
    )
    expected = []
    for column, k in zip(columns, cardinalities):
        x = column.permute(1, 2, 0)
        if not use_full_slice.pick(generator=generator):
            d = LogUniformInt(1, k - 1).sample(generator=generator)
            x = x[..., torch.randperm(k, generator=generator)[:d]]
        rows = torch.rand((2, 8), generator=generator).argsort(dim=-1)[:, :k]
        centers = x[torch.arange(2)[:, None], rows]
        distances = (x[:, :, None] - centers[:, None]).square().sum(dim=-1)
        expected.append(distances.argmin(dim=-1))

    torch.testing.assert_close(values, torch.stack(expected))
    for actual, original in zip(feedback.unbind(), columns):
        torch.testing.assert_close(actual, original)
