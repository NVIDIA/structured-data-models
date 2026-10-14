# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import pytest
import torch
from train.kumo.tabular.train import main

import sdm


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_training_checkpoint(tmp_path: Path, task: str) -> None:
    output = tmp_path / task
    main(["--task", task, "--output", str(output)])
    checkpoint = torch.load(
        output / "model.pt", map_location="cpu", weights_only=True
    )
    assert checkpoint["task"] == task
    model = sdm.models.KumoTabular(task=task, size="small", pretrained=False)
    model.load_state_dict(checkpoint["model"])
    parameters = list(model.parameters())
    assert all(torch.isfinite(parameter).all() for parameter in parameters)
