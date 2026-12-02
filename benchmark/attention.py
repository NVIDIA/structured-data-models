# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Attention backends and key/value cache dtypes of benchmark runs."""

import argparse
import hashlib
import json
from collections import Counter
from typing import Any

import torch

from sdm.nn import Attention

# The in-context learning layers of the tabular models:
ICL = "*icl_block.layers.*"

# Arguments of `sdm.models.ICLModel.set_attention` by run label:
ATTENTION_PRESETS: dict[str, dict[str, Any]] = {
    "torch": {},
    "fa3": {"backend": "fa3"},
    "fp8-cache": {"kv_cache_dtype": {ICL: "fp8_per_head"}},
    "fp8-icl": {
        "backend": {ICL: "fp8"},
        "kv_cache_dtype": {ICL: "fp8_per_head"},
    },
}


def add_attention_arg(parser: argparse.ArgumentParser) -> None:
    """Add the ``--attention`` flag shared by the benchmarks."""
    parser.add_argument(
        "--attention",
        default="torch",
        help=(
            f"Attention preset, one of {', '.join(ATTENTION_PRESETS)}, or a "
            "JSON object of 'sdm.models.ICLModel.set_attention' arguments "
            "with an optional 'name' for results."
        ),
    )


def parse_attention(value: str) -> tuple[str, dict[str, Any]]:
    """Return the label and ``set_attention`` arguments of ``--attention``."""
    if value in ATTENTION_PRESETS:
        return value, ATTENTION_PRESETS[value]
    settings = json.loads(value)
    name = settings.pop("name", None)
    if name is None:
        digest = hashlib.sha1(json.dumps(settings, sort_keys=True).encode())
        name = f"custom-{digest.hexdigest()[:8]}"
    return name, settings


def attention_layers(model: torch.nn.Module) -> dict[str, int]:
    """Count the attention layers of ``model`` by backend and K/V dtype."""
    return dict(
        Counter(
            f"{type(layer.sdpa.backend).__name__}"
            f"+{type(layer.kv_cache_dtype).__name__}"
            for layer in model.modules()
            if isinstance(layer, Attention)
        )
    )
