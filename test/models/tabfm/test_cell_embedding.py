# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from sdm.models.tabfm.cell_embedding import CellEmbedding
from sdm.testing import withCUDA


@withCUDA
def test_cell_embedding(device: torch.device) -> None:
    module = CellEmbedding(
        channels=8,
        group_size=3,
        num_frequencies=2,
        device=device,
    ).eval()

    x = torch.randn(6, 4, device=device)
    categorical_mask = torch.tensor([True, False, True, False], device=device)

    with torch.no_grad():
        out1 = module(x, categorical_mask)
    assert out1.size() == (6, 4, 8)
    assert out1.device == device

    with torch.no_grad():
        out2 = module(x, categorical_mask, batch_size_limit=8)
    torch.testing.assert_close(out1, out2)

    buffer = torch.empty(6, 4, 8, device=device)
    with torch.no_grad():
        out3 = module(x, categorical_mask, out=buffer)
    assert out3 is buffer
    torch.testing.assert_close(out3, out1)

    out4 = module(x, categorical_mask)
    torch.testing.assert_close(out4, out1)
    out4.sum().backward()
    assert module.num_lin.weight.grad is not None
    assert module.cat_lin.weight.grad is not None


@withCUDA
def test_cell_embedding_mixed_groups(device: torch.device) -> None:
    module = CellEmbedding(
        channels=8, group_size=3, num_frequencies=2, device=device
    )
    x = torch.randn(2, 5, 4, device=device)
    mask = torch.tensor(
        [[True, False, True, False], [False, True, True, False]],
        device=device,
    )

    # Project each group member separately, including wraparound columns.
    with torch.inference_mode():
        expected = x.new_zeros(2, 5, 4, 8)
        for i, shift in enumerate((0, 1, 3)):
            values = x.roll(-shift, dims=-1).unsqueeze(-1)
            cat = values * module.cat_freq[i]
            num = values * module.num_freq[i]
            expected += torch.where(
                mask.roll(-shift, dims=-1)[:, None, :, None],
                module.cat_lin(torch.cat([cat.sin(), cat.cos()], dim=-1)),
                module.num_lin(torch.cat([num.sin(), num.cos()], dim=-1)),
            )
        out = module(x, mask, columns=slice(1, 4), batch_size_limit=12)
    torch.testing.assert_close(out, expected[..., 1:, :])


@withCUDA
@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_cell_embedding_mixed_dtype_output(
    device: torch.device,
    compiled: bool,
    dtype: torch.dtype,
    request: pytest.FixtureRequest,
) -> None:
    if compiled:
        request.getfixturevalue("compilation")

    module = CellEmbedding(
        channels=8, group_size=3, num_frequencies=2, device=device
    )
    x = torch.randn(6, 4, device=device, dtype=torch.float64)
    categorical_mask = torch.tensor([True, False, True, False], device=device)
    storage = torch.zeros(6, 6, 8, device=device, dtype=dtype)
    buffer = storage[:, 1:-1]
    forward = torch.compile(module, fullgraph=True) if compiled else module

    with torch.inference_mode():
        expected = module(x, categorical_mask)
        chunked = module(x, categorical_mask, batch_size_limit=8)
        actual = forward(x, categorical_mask, batch_size_limit=8, out=buffer)

    assert actual is buffer
    torch.testing.assert_close(chunked.float(), expected)
    torch.testing.assert_close(actual.float(), expected)
    assert (storage[:, [0, -1]] == 0).all()
