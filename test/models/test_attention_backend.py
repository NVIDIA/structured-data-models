# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from typing import Any

import pytest
import torch
from torch import Tensor

from sdm.models import Chronos2, KumoForecast, TimesFM3
from sdm.nn.attention_backend import TorchAttentionBackend


class HeadSizes(TorchAttentionBackend):
    def __init__(self) -> None:
        self.head_sizes: set[int] = set()

    def forward(self, query: Tensor, *args: Any, **kwargs: Any) -> Tensor:
        self.head_sizes.add(query.size(-1))
        return super().forward(query, *args, **kwargs)


@pytest.mark.parametrize(
    ("model_cls", "kwargs", "head_sizes"),
    [
        (Chronos2, {}, {64}),
        (TimesFM3, {}, {80}),
        (KumoForecast, {}, {64, 128}),
        (KumoForecast, {"missingness": True}, {64, 128}),
    ],
)
def test_attention_backend(
    model_cls: type[Chronos2 | TimesFM3 | KumoForecast],
    kwargs: dict[str, Any],
    head_sizes: set[int],
) -> None:
    backend = HeadSizes()
    model = model_cls(pretrained=False, attention_backend=backend, **kwargs)
    model(torch.empty(512, 0), torch.randn(512, 2), torch.empty(24, 0))

    assert backend.head_sizes == head_sizes
