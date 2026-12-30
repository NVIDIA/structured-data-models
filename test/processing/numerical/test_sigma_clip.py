# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import math
from typing import Literal

import pytest
import torch

from sdm import TableTensor
from sdm.processing import ClipSigma
from sdm.testing import onlyCUDA, withCUDA, withDevice


@withDevice
def test_clip_sigma_fit_precision(device: torch.device) -> None:
    inp = torch.tensor(
        [[1500], [2000], [2500], [9000]], dtype=torch.float16, device=device
    )
    out = ClipSigma(threshold=1.0).fit_transform(TableTensor.from_tensor(inp))
    torch.testing.assert_close(out.numerical, inp.clamp(max=2500))


@withCUDA
def test_clip_sigma_two_stage_outlier_behavior(
    device: torch.device,
) -> None:
    dtype = torch.float64
    inp = torch.tensor(
        [[0.0], [1.0], [2.0], [100.0]],
        dtype=dtype,
        device=device,
    )

    processor = ClipSigma(threshold=1.0, method="log").fit(
        TableTensor.from_tensor(inp)
    )
    transformed = processor.transform(TableTensor.from_tensor(inp)).numerical

    assert torch.allclose(
        processor.lower_bound,
        torch.tensor([[0.0]], dtype=dtype, device=device),
    )
    assert torch.allclose(
        processor.upper_bound,
        torch.tensor([[2.0]], dtype=dtype, device=device),
    )
    assert transformed[-1, 0] < inp[-1, 0]
    assert torch.allclose(
        transformed[-1, 0],
        torch.log1p(torch.tensor(100.0, dtype=dtype, device=device)) + 2.0,
    )


def test_clip_sigma_hard_clamps_to_bounds() -> None:
    inp = torch.tensor([[0.0], [1.0], [2.0], [100.0]], dtype=torch.float64)
    table = TableTensor.from_tensor(inp)

    processor = ClipSigma(threshold=1.0).fit(table)
    transformed = processor.transform(table).numerical

    expected = torch.tensor([[0.0], [1.0], [2.0], [2.0]], dtype=torch.float64)
    assert torch.equal(transformed, expected)

    query = TableTensor.from_tensor(
        torch.tensor(
            [[-torch.inf], [-100.0], [1.0], [100.0], [torch.inf], [torch.nan]],
            dtype=torch.float64,
        )
    )
    torch.testing.assert_close(
        processor.transform(query).numerical,
        torch.tensor(
            [[0.0], [0.0], [1.0], [2.0], [2.0], [torch.nan]],
            dtype=torch.float64,
        ),
        equal_nan=True,
    )


@withCUDA
def test_clip_sigma_asinh_compresses_excess(device: torch.device) -> None:
    context = torch.tensor([[0.0], [1.0], [2.0], [100.0]], device=device)
    query = torch.tensor(
        [[-3.0], [0.0], [1.0], [2.0], [7.0], [torch.nan]],
        device=device,
    )
    processor = ClipSigma(threshold=1.0, method="asinh").fit(
        TableTensor.from_tensor(context)
    )

    expected = query.new_tensor(
        [
            [-math.asinh(3.0)],
            [0.0],
            [1.0],
            [2.0],
            [2.0 + math.asinh(5.0)],
            [torch.nan],
        ]
    )
    torch.testing.assert_close(
        processor.transform(TableTensor.from_tensor(query)).numerical,
        expected,
        equal_nan=True,
    )


def test_clip_sigma_matches_tabicl_reference_values() -> None:
    dtype = torch.float64
    inp = torch.tensor(
        [
            [-8.0, 1.0],
            [-1.0, 2.0],
            [0.0, 3.0],
            [1.0, 4.0],
            [20.0, 5.0],
        ],
        dtype=dtype,
    )

    processor = ClipSigma(threshold=1.5, method="log").fit(
        TableTensor.from_tensor(inp)
    )
    transformed = processor.transform(TableTensor.from_tensor(inp)).numerical

    assert torch.allclose(
        processor.lower_bound,
        torch.tensor([[-8.123724356958, 0.628291754874]], dtype=dtype),
    )
    assert torch.allclose(
        processor.upper_bound,
        torch.tensor([[4.123724356958, 5.371708245126]], dtype=dtype),
    )
    assert torch.allclose(
        transformed,
        torch.tensor(
            [
                [-8.0, 1.0],
                [-1.0, 2.0],
                [0.0, 3.0],
                [1.0, 4.0],
                [7.168246794681, 5.0],
            ],
            dtype=dtype,
        ),
    )


@withCUDA
def test_clip_sigma_fits_leading_batches_independently(
    device: torch.device,
) -> None:
    context = torch.tensor(
        [
            [[0.0], [1.0], [2.0], [100.0]],
            [[10.0], [12.0], [14.0], [200.0]],
        ],
        dtype=torch.float64,
        device=device,
    )

    processor = ClipSigma(threshold=1.0, method="log").fit(
        TableTensor.from_tensor(context)
    )
    transformed = processor.transform(
        TableTensor.from_tensor(
            torch.tensor(
                [[[-100.0], [100.0]], [[-200.0], [200.0]]],
                dtype=torch.float64,
                device=device,
            )
        )
    ).numerical

    torch.testing.assert_close(
        transformed,
        torch.tensor(
            [
                [[-4.61512051684126], [6.61512051684126]],
                [[4.696695091940924], [19.303304908059076]],
            ],
            dtype=torch.float64,
            device=device,
        ),
    )


@withCUDA
@pytest.mark.parametrize(
    "missing", [float("nan"), float("inf"), -float("inf")]
)
def test_clip_sigma_preserves_nonfinite(
    device: torch.device,
    missing: float,
) -> None:
    inp = torch.tensor(
        [
            [0.0, missing],
            [1.0, 10.0],
            [2.0, 12.0],
            [100.0, 14.0],
        ],
        device=device,
    )

    processor = ClipSigma(threshold=1.0, method="log")
    out = processor.fit_transform(TableTensor.from_tensor(inp))

    torch.testing.assert_close(
        out.numerical,
        torch.tensor(
            [
                [0.0, missing],
                [1.0, 10.0],
                [2.0, 12.0],
                [6.6151205, 14.0],
            ],
            device=device,
        ),
        equal_nan=True,
    )


@onlyCUDA
@pytest.mark.parametrize("method", ["log", "asinh"])
def test_clip_sigma_row_chunks_match_single_chunk(
    monkeypatch: pytest.MonkeyPatch,
    method: Literal["log", "asinh"],
) -> None:
    inp = torch.randn(2, 50, 3, device="cuda", dtype=torch.float64)
    inp[:, ::7, 0] = float("nan")
    inp[:, 3, 1] = float("inf")
    processor = ClipSigma(threshold=1.0, method=method)
    processor.fit(TableTensor.from_tensor(inp))
    query = TableTensor.from_tensor(inp.float() * 3)

    # Passes run without autograd:
    with torch.inference_mode():
        expected = processor.transform(query)
        # Passes of a single row:
        monkeypatch.setenv("SDM_CHUNK_MEMORY_FRACTION", "1e-12")
        out = processor.transform(query)

    assert out.numerical.dtype == torch.float64
    torch.testing.assert_close(
        out.numerical,
        expected.numerical,
        rtol=0,
        atol=0,
        equal_nan=True,
    )
