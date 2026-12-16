# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import functools
from typing import Literal

import pytest
import torch

from sdm import CategoricalTensor, TableTensor
from sdm.models import Causilo1_5
from sdm.models.causilo1_5 import model as causilo_module
from sdm.testing import onlyCUDA, withCUDA


@pytest.fixture
def tiny_core(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        causilo_module,
        "_Causilo1_5",
        functools.partial(
            causilo_module._Causilo1_5,
            channels=8,
            num_embedding_layers=1,
            num_embedding_col_heads=2,
            num_embedding_row_heads=2,
            num_inducing_points=3,
            num_icl_layers=2,
            num_icl_heads=2,
        ),
    )


@withCUDA
@pytest.mark.usefixtures("tiny_core")
@pytest.mark.parametrize("task", ["classification", "regression"])
def test_forward(
    device: torch.device, task: Literal["classification", "regression"]
) -> None:
    model = Causilo1_5(task=task, pretrained=False, device=device)
    x = TableTensor(
        numerical=torch.randn(8, 3, device=device),
        categorical=CategoricalTensor.from_tensor(
            torch.randint(0, 2, (8, 3), device=device)
        ),
    )
    x_context, x_query = x.split(5, dim=0)

    if task == "classification":
        y_context = torch.tensor([[20], [7], [100], [7], [20]], device=device)
        columns = ("7", "20", "100")
    else:
        y_context = torch.randn(5, 1, device=device)
        columns = tuple(f"q{i:03d}" for i in range(1, 1000))

    out = model(
        x_context=x_context,
        y_context=y_context,
        x_query=x_query,
        num_estimators=3,
        generator=torch.Generator(device=device).manual_seed(0),
    )
    assert out.size() == (x_query.size(0), len(columns))
    assert set(out.numerical_columns) == set(columns)
    assert out.dtype == x_context.dtype
    assert out.device == device
    assert torch.is_inference(out)
    assert out.numerical.isfinite().all()

    model.fit(
        x=x_context,
        y=y_context,
        num_estimators=3,
        generator=torch.Generator(device=device).manual_seed(0),
    )
    assert model.predict(x_query).allclose(out, atol=1e-4, rtol=1e-4)


@onlyCUDA
@pytest.mark.usefixtures("tiny_core")
def test_autocast() -> None:
    model = Causilo1_5(task="regression", pretrained=False, device="cuda")
    x_context, x_query = torch.randn(8, 3, device="cuda").split(5, dim=0)
    y_context = torch.randn(5, 1, device="cuda")

    expected = model(x_context, y_context, x_query, num_estimators=1)
    with torch.autocast("cuda", dtype=torch.float16):
        actual = model(x_context, y_context, x_query, num_estimators=1)

    assert actual.dtype == expected.dtype == torch.float32
    assert actual.size() == expected.size()
    assert actual.numerical.isfinite().all()


@pytest.mark.usefixtures("tiny_core")
def test_ecoc() -> None:
    model = Causilo1_5(task="classification", pretrained=False)
    x_context, x_query = torch.randn(26, 4).split(22, dim=0)
    y_context = torch.arange(11).repeat(2).unsqueeze(-1)

    expected = model(
        x_context=x_context,
        y_context=y_context,
        x_query=x_query,
        num_estimators=4,
        estimator_batch_size=1,
        generator=torch.Generator().manual_seed(0),
    )
    assert set(expected.numerical_columns) == {
        str(label) for label in range(11)
    }
    torch.testing.assert_close(expected.numerical.sum(dim=-1), torch.ones(4))

    model.fit(
        x=x_context,
        y=y_context,
        num_estimators=4,
        estimator_batch_size=2,
        generator=torch.Generator().manual_seed(0),
    )
    actual = model.predict(x_query)
    assert actual.columns == expected.columns
    torch.testing.assert_close(actual.numerical, expected.numerical)
