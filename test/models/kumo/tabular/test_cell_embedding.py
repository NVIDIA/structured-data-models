# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from sdm.cache import Cache
from sdm.models.kumo.tabular.cell_embedding import CellEmbedding
from sdm.testing import withCUDA


@withCUDA
def test_cell_embedding(device: torch.device) -> None:
    module = CellEmbedding(
        channels=8,
        group_size=3,
        num_frequencies=2,
        device=device,
    )
    x = torch.randn(2, 6, 4, device=device)
    x[0, 0, 0] = torch.nan
    x[0, 1, 1] = torch.nan
    x[0, 4, 2] = torch.nan
    x[1, :3, 3] = torch.nan
    categorical_mask = torch.tensor(
        [[True, False, True, False], [False, True, False, True]],
        device=device,
    )

    expected = module(x, categorical_mask, train_size=3)
    with torch.no_grad():
        out = module(x, categorical_mask, train_size=3, cache=Cache())
        buffer = out.new_empty((2, 6, 5, 8))[..., 1:, :]
        chunked = module(
            x=x,
            categorical_mask=categorical_mask,
            train_size=3,
            batch_size_limit=8,
            out=buffer,
        )
    assert out.size() == (2, 6, 4, 8)
    assert out.device == device
    assert out.isfinite().all()
    assert chunked is buffer
    torch.testing.assert_close(out, expected)
    torch.testing.assert_close(chunked, expected)


@withCUDA
def test_cell_embedding_num_columns(device: torch.device) -> None:
    module = CellEmbedding(
        channels=8, group_size=3, num_frequencies=2, device=device
    )
    x = torch.randn(2, 6, 5, device=device)
    x[:, 1, 1] = torch.nan
    categorical_mask = torch.tensor(
        [[False, True, False, False, True], [True, False, False, True, False]],
        device=device,
    )
    num_columns = torch.tensor([3, 4], device=device)
    actual = module(x, categorical_mask, train_size=3, num_columns=num_columns)
    for index, columns in enumerate([3, 4]):
        expected = module(
            x[index, :, :columns],
            categorical_mask[index, :columns],
            train_size=3,
        )
        torch.testing.assert_close(actual[index, :, :columns], expected)


def test_cell_embedding_imputes_from_context_only() -> None:
    module = CellEmbedding(
        channels=4,
        group_size=1,
        num_frequencies=2,
    )
    with torch.no_grad():
        module.nan_lin.weight.fill_(1.0)
    categorical_mask = torch.tensor([False, False])
    x = torch.tensor(
        [
            [1.0, torch.nan],
            [3.0, torch.nan],
            [torch.nan, torch.nan],
            [100.0, 7.0],
        ],
    )
    imputed = torch.tensor([[1.0, 0.0], [3.0, 0.0], [2.0, 0.0], [100.0, 7.0]])

    out = module(x, categorical_mask, train_size=2)
    expected = module(imputed, categorical_mask, train_size=2)
    torch.testing.assert_close(out, expected + x.isnan().unsqueeze(-1))


@withCUDA
@pytest.mark.parametrize("per_table_train_size", [False, True])
def test_cell_embedding_row_slices(
    device: torch.device,
    per_table_train_size: bool,
) -> None:
    module = CellEmbedding(
        channels=8, group_size=3, num_frequencies=2, device=device
    )
    x = torch.randn(2, 6, 5, device=device)
    x[0, 0, 0] = torch.nan
    x[0, 4, 2] = torch.nan
    x[1, :4, 3] = torch.nan
    x[:, 1, 1] = torch.nan
    x[1, 5, 0] = torch.nan
    categorical_mask = torch.tensor(
        [[False, True, False, False, True], [True, False, False, True, False]],
        device=device,
    )
    num_columns = torch.tensor([3, 5], device=device)
    train_size: int | torch.Tensor = 3
    if per_table_train_size:
        train_size = torch.tensor([2, 4], device=device)

    expected = module(
        x=x,
        categorical_mask=categorical_mask,
        train_size=train_size,
        num_columns=num_columns,
    )
    impute_mean = module.impute_mean(x, train_size)
    for rows in (slice(0, 2), slice(2, 5), slice(5, 6)):
        actual = module(
            x=x[..., rows, :],
            categorical_mask=categorical_mask,
            impute_mean=impute_mean,
            num_columns=num_columns,
        )
        torch.testing.assert_close(actual, expected[..., rows, :, :])


def test_cell_embedding_impute_mean_cache() -> None:
    module = CellEmbedding(channels=8, group_size=3, num_frequencies=2)
    x = torch.randn(2, 6, 4)
    x[0, :3, 0] = torch.nan
    x[1, 1, 2] = torch.nan
    x[:, 4, :] = torch.nan
    categorical_mask = torch.tensor([False, True, False, True])

    cache = Cache()
    expected = module(x, categorical_mask, train_size=3, cache=cache)
    impute_mean = module.impute_mean(x, 3)
    cache.freeze()

    query = x[..., 3:, :]
    replayed = module(query, categorical_mask, cache=cache)
    torch.testing.assert_close(replayed, expected[..., 3:, :, :])
    replayed_mean = module.impute_mean(query, None, cache=cache)
    torch.testing.assert_close(replayed_mean, impute_mean)

    cache = Cache()
    module(x, categorical_mask, impute_mean=impute_mean, cache=cache)
    assert len(cache) == 0


@withCUDA
def test_cell_embedding_bfloat16_out_rounding(
    device: torch.device,
) -> None:
    module = CellEmbedding(
        channels=1, group_size=3, num_frequencies=1, device=device
    )
    with torch.no_grad():
        for projection in (module.num_lin, module.cat_lin):
            projection.weight.zero_()
            projection.bias.fill_(-0.5)
        module.nan_lin.weight.copy_(
            torch.tensor([[1.0, 0.5, 1 / 256]], device=device)
        )
    x = torch.full((3, 2), torch.nan, device=device)
    categorical_mask = torch.tensor([False, True], device=device)

    with (
        torch.inference_mode(),
        torch.autocast(device.type, dtype=torch.bfloat16),
    ):
        expected = module(x, categorical_mask, train_size=2)
        buffer = torch.empty_like(expected)
        actual = module(
            x=x,
            categorical_mask=categorical_mask,
            train_size=2,
            batch_size_limit=2,
            out=buffer,
        )

    # Rounding the NaN projection before adding cancels the Fourier result;
    # fused accumulation instead leaves 1/256 in the output.
    assert actual is buffer
    torch.testing.assert_close(expected, torch.zeros_like(expected))
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
