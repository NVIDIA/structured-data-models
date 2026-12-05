# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import copy

import pytest
import torch
from torch._dynamo.testing import CompileCounter

from sdm.models import KumoAnomaly
from sdm.models.kumo.timeseries.anomaly.model import _KumoAnomaly
from sdm.testing import withCUDA


@withCUDA
def test_forward(device: torch.device) -> None:
    model = KumoAnomaly(pretrained=False, device=device)
    x = torch.randn(2, 130, 3, device=device)

    out = model(x, num_samples=1, num_steps=1)
    assert out.size() == (2, 130, 3)
    assert out.columns["numerical"] == ("mae",)
    assert out.columns["categorical"] == ("scs", "macs")
    assert out.device == device
    assert out.numerical.isfinite().all()
    assert (out.numerical >= 0).all()
    for categories in out.categorical.categories:
        torch.testing.assert_close(
            categories, torch.tensor([False, True], device=device)
        )


@pytest.mark.usefixtures("compilation")
def test_compile() -> None:
    counter = CompileCounter()
    model = KumoAnomaly(
        pretrained=False,
        compile={"backend": counter, "fullgraph": True},
    )
    model.model = _KumoAnomaly(
        in_channels=4,
        time_channels=8,
        feature_channels=8,
        channels=16,
        num_layers=1,
        num_heads=2,
        embedding_channels=16,
    ).eval()

    # Batches of windows of all sizes share one graph, with one more for a
    # single window. Copies run uncompiled.
    for size in ((2, 130, 3), (50, 1), (3, 250, 2)):
        x = torch.randn(size)
        reference = copy.deepcopy(model)
        out, expected = (
            m(
                x,
                num_samples=2,
                num_steps=3,
                generator=torch.Generator().manual_seed(0),
            )
            for m in (model, reference)
        )
        torch.testing.assert_close(out.numerical, expected.numerical)
        assert reference._compiled_predict_noise is None
    assert counter.frame_count == 2
