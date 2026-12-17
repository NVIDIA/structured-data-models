# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Callable
from dataclasses import dataclass

import torch

import sdm


@dataclass(frozen=True)
class ModelConfig:
    name: str
    factory: Callable[[torch.device], sdm.models.ICLModel]
    autocast_dtype: torch.dtype
    num_estimators: int = 1
    max_context_size: int | None = None
    max_variates: int | None = None
    cross_learning: bool = False
    max_batch_series: int | None = None
    # Run one estimator if all targets have context minimum zero, as upstream
    # Chronos-3 skips its sign-flipped forecast then:
    single_estimator_at_zero_minimum: bool = False
    # Forecast zero for targets without finite context values, as upstream
    # Chronos-3 does by default:
    zero_unobserved: bool = False

    def num_estimators_for(self, y: torch.Tensor) -> int:  # [..., R, Y]
        if self.single_estimator_at_zero_minimum:
            zeros = (y == 0).any(dim=-2)
            negatives = (y < 0).any(dim=-2)
            if (zeros & ~negatives).all():
                return 1
        return self.num_estimators


MODEL_CONFIGS = {
    "chronos2": ModelConfig(
        name="Chronos2",
        factory=lambda device: sdm.models.Chronos2(device=device),
        autocast_dtype=torch.float16,
        num_estimators=1,
        max_context_size=8_192,
        max_variates=None,
        cross_learning=True,
    ),
    "chronos3": ModelConfig(
        name="Chronos3",
        factory=lambda device: sdm.models.Chronos3(device=device),
        autocast_dtype=torch.float16,
        num_estimators=2,
        max_context_size=32_768,
        max_variates=None,
        cross_learning=True,
        max_batch_series=128,
        single_estimator_at_zero_minimum=True,
        zero_unobserved=True,
    ),
    "timesfm3": ModelConfig(
        name="TimesFM3",
        factory=lambda device: sdm.models.TimesFM3(
            accept_license=True,
            device=device,
        ),
        autocast_dtype=torch.bfloat16,
        num_estimators=2,
        max_context_size=15_360,
        max_variates=32,
    ),
}
