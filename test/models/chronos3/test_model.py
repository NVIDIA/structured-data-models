# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from sdm import TableTensor
from sdm.models import Chronos3
from sdm.nn import TransformerBlock


@pytest.mark.parametrize(
    ("cross_learning", "horizon"), [(False, 1031), (True, 19)]
)
def test_forecast(
    cross_learning: bool, horizon: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = Chronos3(size="tiny", pretrained=False)
    # Give the untrained model nontrivial, history-dependent group rotations.
    for name, parameter in model.named_parameters():
        if name.endswith(".signal"):
            torch.nn.init.normal_(parameter, std=0.1)
    steps = torch.arange(37, dtype=torch.float32)
    features = torch.stack((steps.sin(), steps.cos()), dim=-1).expand(
        2, -1, -1
    )
    targets = features.clone()
    targets[0, :20, 0] = torch.nan
    targets[1, :, 1] = 4.5
    future = torch.arange(horizon).float().sin().expand(2, -1).unsqueeze(-1)
    x = TableTensor.from_tensor(features, columns=["history", "known"])
    y = TableTensor.from_tensor(targets, columns=["a", "b"])
    query = TableTensor.from_tensor(future, columns=["known"])

    pred = model(x, y, query, num_estimators=1, cross_learning=cross_learning)
    assert pred.shape == (2, horizon, 206)
    assert pred.numerical_columns[:3] == ("a__q001", "a__q005", "a__q01")
    assert pred.numerical_columns[103] == "b__q001"
    assert pred.numerical_columns[-1] == "b__q999"
    assert pred.numerical.isfinite().all()
    assert (pred.numerical.unflatten(-1, (2, 103)).diff(dim=-1) >= 0).all()

    model.fit(
        x=x,
        y=y,
        num_estimators=1,
        context_only_columns=["history"],
        cross_learning=cross_learning,
    )
    monkeypatch.setattr(
        TransformerBlock, "auto_batch_size_limit", lambda *args, **kwargs: 5
    )
    torch.testing.assert_close(model.predict(query).numerical, pred.numerical)
