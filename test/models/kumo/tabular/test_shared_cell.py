# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Preserve native cell projection and imputation behavior."""

import pytest
import torch

from sdm.models.kumo.tabular.cell_embedding import CellEmbedding as KumoCell
from sdm.models.tabfm.cell_embedding import CellEmbedding as TabFMCell


@pytest.mark.parametrize("cell_type", [TabFMCell, KumoCell])
def test_compiled_heterogeneous_column_groups(cell_type, compilation):
    module = cell_type(channels=8, group_size=5, num_frequencies=3).eval()
    x = torch.arange(70).reshape(2, 7, 5).float().sin()
    mask = (torch.arange(5) % 2 == 0).expand(2, -1)
    kwargs = {"train_size": 3} if cell_type is KumoCell else {}
    if cell_type is KumoCell:
        x[:, 1, 0] = torch.nan
    counts = torch.tensor([1, 3])
    storage = torch.zeros(2, 7, 4, 8)
    out = storage[..., 1::2, :]
    compiled = torch.compile(module, fullgraph=True)
    with torch.inference_mode():
        expected = torch.stack(
            [
                module(x[i, :, :n], mask[i, :n], **kwargs)[
                    ..., torch.tensor([1, 3]) % n, :
                ]
                for i, n in enumerate([1, 3])
            ]
        )
        actual = compiled(
            x,
            mask,
            columns=slice(1, 5, 2),
            num_columns=counts,
            batch_size_limit=4,
            out=out,
            **kwargs,
        )
    assert actual is out
    torch.testing.assert_close(actual, expected)
    assert torch.equal(
        storage[..., ::2, :], torch.zeros_like(storage[..., ::2, :])
    )
