# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

import sdm
from sdm.explain import LOCOExplainer
from sdm.testing import withCUDA


@withCUDA
@pytest.mark.parametrize("dtype", [torch.int64, torch.float32])
def test_loco_explainer(
    dtype: torch.dtype,
    device: torch.device,
) -> None:
    x = sdm.TableTensor(
        columns={"numerical": ["A"], "categorical": ["B"]},
        numerical=torch.randn(32, 1, device=device),
        categorical=sdm.CategoricalTensor(
            code=torch.randint(0, 2, (32, 1), device=device),
            categories=(torch.arange(2, device=device),),
        ),
    )
    y = x["A"] if dtype.is_floating_point else x["B"]

    model = sdm.models.TabICLv2(pretrained=False, device=device)

    out = LOCOExplainer().explain(
        model,
        x_context=x,
        y_context=y,
        x_query=x,
        y_query=y,
    )
    assert out.size() == (1, 2)
    assert out.device == device
    assert out.numerical_columns == ("A", "B")


def test_repr() -> None:
    assert repr(LOCOExplainer()) == "LOCOExplainer(scoring=default_scoring)"
