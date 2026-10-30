# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tabular prior activation components."""

from sdm.prior.tabular.activation.base import Activation
from sdm.prior.tabular.activation.callable import CallableActivation
from sdm.prior.tabular.activation.standardized import StandardizedActivation
from sdm.prior.tabular.activation.parametric import (
    ReLUPowActivation,
    SignPowActivation,
    InversePowActivation,
    IntegerPowActivation,
)
from sdm.prior.tabular.activation.mixture import MixtureActivation
from sdm.prior.tabular.activation.fixed import (
    identity,
    heaviside,
    gaussian,
    unit_indicator,
    softmax,
    one_hot_argmax,
    argsort,
    log_abs,
    rank,
    modulo,
)

__all__ = [
    "Activation",
    "CallableActivation",
    "StandardizedActivation",
    # Parametric:
    "ReLUPowActivation",
    "SignPowActivation",
    "InversePowActivation",
    "IntegerPowActivation",
    # Combos:
    "MixtureActivation",
    # Functions for CallableActivation:
    "identity",
    "heaviside",
    "gaussian",
    "unit_indicator",
    "softmax",
    "one_hot_argmax",
    "argsort",
    "log_abs",
    "rank",
    "modulo",
]
