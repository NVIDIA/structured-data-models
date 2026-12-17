# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Broadcast-row means retain compact storage through grouping and chunks."""

from unittest.mock import patch

import pytest
import torch

from sdm.models.kumo.tabular.cell_embedding import CellEmbedding


@pytest.mark.parametrize("rows", [0, 1, 7])
@pytest.mark.parametrize("prefix", [False, True])
@pytest.mark.parametrize("limit", [None, 4])
def test_compact_mean_matches_native(rows, prefix, limit):
    cell = CellEmbedding(channels=8, group_size=5, num_frequencies=3)
    x = torch.arange(2 * rows * 5).reshape(2, rows, 5).float().sin()
    if rows:
        x[:, 0, 0] = torch.nan
    mask = (torch.arange(5) % 2 == 0).expand(2, -1)
    mean = torch.arange(10).reshape(2, 1, 5).float() / 7
    counts = torch.tensor([1, 3]) if prefix else None
    index = cell._group_indices(5, slice(1, 5, 2), counts, x.device)
    storage = torch.zeros(2, rows, 4, 8)
    out = storage[..., 1::2, :]
    seen = []
    original = cell._forward

    def observe(*args, impute_mean, **kwargs):
        seen.append(
            (impute_mean.shape, impute_mean.untyped_storage().nbytes())
        )
        return original(*args, impute_mean=impute_mean, **kwargs)

    with torch.inference_mode():
        expected = cell(
            x,
            mask,
            columns=slice(1, 5, 2),
            impute_mean=mean,
            num_columns=counts,
        )
        with patch.object(cell, "_forward", observe):
            actual = cell._forward_indexed(
                x,
                mask,
                index,
                impute_mean=mean,
                batch_size_limit=limit,
                out=out,
            )
    assert actual is out
    torch.testing.assert_close(actual, expected)
    assert torch.equal(
        storage[..., ::2, :], torch.zeros_like(storage[..., ::2, :])
    )
    assert all(shape[-3] == 1 for shape, size in seen)
    assert all(size == 2 * 1 * 2 * 5 * 4 for shape, size in seen)
