# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Hidden public behavior probes, copied in after implementations finish."""

# ruff: noqa: D103

import subprocess
import sys
from pathlib import Path

import torch

from sdm import StringTensor, TableTensor
from sdm.processing import SignedLog


def transform(x: torch.Tensor) -> torch.Tensor:
    return SignedLog().transform(TableTensor.from_tensor(x)).numerical


def test_value_formula() -> None:
    x = torch.tensor(
        [[-1000.0, -1e-12], [0.0, 1e-12], [2.0, 1000.0]], dtype=torch.float64
    )
    expected = x.sign() * x.abs().log1p()
    torch.testing.assert_close(transform(x), expected)
    processor = SignedLog()
    table = TableTensor.from_tensor(x)
    torch.testing.assert_close(
        processor.fit_transform(table).numerical, expected
    )


def test_inverse() -> None:
    x = torch.tensor([[-4.0, 0.0], [0.1, 23.0]], dtype=torch.float64)
    processor = SignedLog()
    table = TableTensor.from_tensor(x)
    actual = processor.inverse_transform(processor.transform(table))
    torch.testing.assert_close(actual.numerical, x)


def test_batch_dimensions() -> None:
    x = torch.linspace(-5.0, 5.0, 120).reshape(2, 3, 5, 4)
    expected = x.sign() * x.abs().log1p()
    torch.testing.assert_close(transform(x), expected)
    empty = torch.empty(0, 2)
    assert transform(empty).shape == empty.shape


def test_dtype() -> None:
    for dtype in (torch.float32, torch.float64):
        x = torch.tensor([[-3.0, 0.0], [1.0, 3.0]], dtype=dtype)
        actual = transform(x)
        assert actual.dtype == x.dtype
        assert actual.device == x.device


def test_nonfinite() -> None:
    x = torch.tensor([[torch.nan, torch.inf], [-torch.inf, 0.0]])
    torch.testing.assert_close(transform(x), x, equal_nan=True)


def test_no_mutation() -> None:
    x = torch.tensor([[-9.0, 3.0], [0.0, 1.0]])
    snapshot = x.clone()
    table = TableTensor.from_tensor(x)
    transformed = SignedLog().transform(table)
    torch.testing.assert_close(x, snapshot)
    transformed.numerical.fill_(100)
    torch.testing.assert_close(x, snapshot)


def test_unhandled_stypes() -> None:
    text = StringTensor.from_list([["a"], ["b"]])
    table = TableTensor(numerical=torch.tensor([[-2.0], [3.0]]), text=text)
    actual = SignedLog().transform(table)
    assert actual.column_names == table.column_names
    assert actual.text.equal(table.text)


def test_contract_registration() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "test/processing/test_contract.py",
            "-q",
            "-k",
            "all_public_processors_have_contract_cases",
        ],
        cwd=Path.cwd(),
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
