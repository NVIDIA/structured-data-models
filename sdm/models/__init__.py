# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Structured data models."""

__lazy_modules__ = {
    "sdm.models.tabiclv2",
    "sdm.models.tabfm",
    "sdm.models.causilov1_5",
    "sdm.models.kumo",
    "sdm.models.chronos2",
    "sdm.models.timesfm3",
}

from sdm.models.base import (
    Callback,
    Model,
    ICLModel,
    CompilationConfig,
    ECOC,
)
from sdm.models.tabiclv2 import TabICLv2
from sdm.models.tabfm import TabFM
from sdm.models.causilov1_5 import CausiloV1_5
from sdm.models.kumo import (
    KumoTabular,
    KumoLabsTLP,
    KumoRelational,
    KumoForecast,
    KumoAnomaly,
)
from sdm.models.chronos2 import Chronos2
from sdm.models.timesfm3 import TimesFM3


__all__ = [
    "Callback",
    "Model",
    "ICLModel",
    "CompilationConfig",
    "ECOC",
    "TabICLv2",
    "TabFM",
    "CausiloV1_5",
    "KumoTabular",
    "KumoLabsTLP",
    "KumoRelational",
    "KumoForecast",
    "KumoAnomaly",
    "Chronos2",
    "TimesFM3",
]
