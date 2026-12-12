# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import math

import pytest
import torch
from torch import Tensor

from sdm.cache import Cache
from sdm.models.causilov1_5.cell_embedding import CellEmbedding
from sdm.testing import withCUDA


def _distinct_values(*shape: int, offset: float, scale: float = 1.0) -> Tensor:
    # Distinct, mixed-sign values, as in the upstream reference scripts.
    values = torch.arange(math.prod(shape)) * 0.37 + offset
    return values.sin().reshape(shape) * scale


def _fill_parameters(
    module: torch.nn.Module,
    spec: dict[str, tuple[float, float]],
) -> None:
    params = dict(module.named_parameters())
    assert params.keys() == spec.keys()
    with torch.no_grad():
        for name, (offset, scale) in spec.items():
            param = params[name]
            param.copy_(
                _distinct_values(*param.size(), offset=offset, scale=scale)
            )


@withCUDA
def test_ecdf_ranks(device: torch.device) -> None:
    # Reference: `causilo.v1_5.nn.ecdf.ecdf_ranks` and `fit_ecdf_context`.
    # Column 0 has ties; column 1 has no finite context value; column 2 has
    # +inf in the context. The last three rows are queries with ties, values
    # outside the context range, NaN and -inf.
    nan, inf = math.nan, math.inf
    table = torch.tensor(
        [
            [0.5, nan, -1.0],
            [-0.25, nan, 2.0],
            [0.5, nan, inf],
            [1.5, nan, 2.0],
            [0.5, 3.0, 2.0],
            [-2.0, nan, nan],
            [9.0, -inf, 0.75],
        ],
        device=device,
    )
    # A second table, so ranks must stay within their own table.
    x = torch.stack([table, -table])

    out = CellEmbedding.ecdf_ranks(x, CellEmbedding.fit_ecdf(x[..., :4, :]))

    expected = torch.tensor(
        [
            [
                [0.5, torch.nan, 0.16666667],
                [0.125, torch.nan, 0.66666669],
                [0.5, torch.nan, torch.nan],
                [0.875, torch.nan, 0.66666669],
                [0.5, torch.nan, 0.66666669],
                [0, torch.nan, torch.nan],
                [1, torch.nan, 0.33333334],
            ],
            [
                [0.5, torch.nan, 0.83333331],
                [0.875, torch.nan, 0.33333334],
                [0.5, torch.nan, torch.nan],
                [0.125, torch.nan, 0.33333334],
                [0.5, torch.nan, 0.33333334],
                [1, torch.nan, torch.nan],
                [0, torch.nan, 0.66666669],
            ],
        ]
    )
    torch.testing.assert_close(out, expected.to(device), equal_nan=True)


@withCUDA
def test_cell_embedding(device: torch.device) -> None:
    # Reference: `causilo.v1_5.nn.embeddings.FeatureEmbedding` without targets.
    module = CellEmbedding(
        channels=4,
        num_frequencies=16,
        num_rank_frequencies=4,
        device=device,
    )
    _fill_parameters(
        module,
        {
            "freq": (0.1, 0.3),
            "rank_freq": (0.2, 0.8),
            "lin.weight": (0.3, 0.3),
            "lin.bias": (0.4, 0.1),
            "nan_lin.weight": (0.5, 0.5),
        },
    )
    # The first three rows are context. Ties, NaN in the context and in a
    # query, a value above the context range, and -inf.
    nan, inf = math.nan, math.inf
    x = torch.tensor(
        [[0.7, nan], [-1.3, 0.2], [0.7, -0.6], [2.4, -0.6], [-inf, nan]],
        device=device,
    )

    out = module(x, train_size=3)

    expected = torch.tensor(
        [
            [
                [2.5911314, -1.8656372, 0.86248255, 0.70980346],
                [0.27865461, 0.45177799, 0.56375539, 0.59943104],
            ],
            [
                [-1.0179332, 0.91539681, -0.30490041, -0.066239916],
                [0.71189839, -0.25970405, -0.016488053, 0.613509],
            ],
            [
                [2.5911314, -1.8656372, 0.86248255, 0.70980346],
                [-0.99329913, 1.1535814, -0.73861867, 0.44048977],
            ],
            [
                [-2.0324178, 2.4942849, -2.0021677, 1.269946],
                [-0.99329913, 1.1535814, -0.73861867, 0.44048977],
            ],
            [
                [0.16166592, -0.1729683, 0.38477528, -0.16239962],
                [0.27865461, 0.45177799, 0.56375539, 0.59943104],
            ],
        ]
    )
    torch.testing.assert_close(out, expected.to(device))

    # The context recorded in `fit` embeds the query rows alone in `predict`.
    cache = Cache()
    module(x[:3], train_size=3, cache=cache)
    replayed = module(x[3:], cache=cache.freeze())
    torch.testing.assert_close(replayed, out[3:])


@withCUDA
def test_cell_embedding_chunks(device: torch.device) -> None:
    # Without gradients, chunks of rows written into a strided buffer give the
    # same embeddings.
    module = CellEmbedding(
        channels=4,
        num_frequencies=16,
        num_rank_frequencies=4,
        device=device,
    )
    nan = math.nan
    x = torch.tensor(
        [
            [[0.7, nan], [-1.3, 0.2], [0.7, -0.6], [2.4, -0.6], [-0.2, nan]],
            [[1.1, -0.4], [nan, 0.9], [-0.5, 0.3], [0.2, 1.7], [0.6, -0.8]],
        ],
        device=device,
    )
    expected = module(x, train_size=3)

    with torch.no_grad():
        torch.testing.assert_close(
            module(x, train_size=3, batch_size_limit=1), expected
        )
        # Columns two to four of a wider buffer, as in `RowEmbedding`.
        buffer = x.new_zeros((2, 5, 5, 4))
        out = module(
            x,
            train_size=3,
            batch_size_limit=1,
            out=buffer[..., 2:4, :],
        )
        assert out.data_ptr() == buffer[..., 2:4, :].data_ptr()
        torch.testing.assert_close(out, expected)
        torch.testing.assert_close(
            buffer[..., :2, :], buffer.new_zeros(2, 5, 2, 4)
        )
        # A half-precision buffer receives the float32 embeddings.
        half = module(
            x,
            train_size=3,
            out=x.new_empty((2, 5, 2, 4), dtype=torch.float16),
        )
        torch.testing.assert_close(half, expected.half())

    with pytest.raises(RuntimeError, match="only supported when gradients"):
        module(x, train_size=3, out=buffer[..., 2:4, :])

    expected.sum().backward()
    assert module.lin.weight.grad is not None
    assert module.nan_lin.weight.grad is not None


def test_cell_embedding_rejects_broadcastable_output() -> None:
    module = CellEmbedding(
        channels=4, num_frequencies=2, num_rank_frequencies=2
    )
    with (
        torch.inference_mode(),
        pytest.raises(ValueError, match="'out' has an incorrect shape"),
    ):
        module(torch.zeros(6, 3), train_size=4, out=torch.empty(1, 6, 3, 4))
