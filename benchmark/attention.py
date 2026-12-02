# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Attention backend and key/value cache dtype options of the benchmarks."""

import argparse
import re
from collections import Counter
from collections.abc import Sequence

import torch

import sdm


def add_attention_args(parser: argparse.ArgumentParser) -> None:
    """Add the attention flags shared by the benchmarks."""
    parser.add_argument(
        "--attention_backend",
        "--attention-backend",
        action="append",
        default=[],
        metavar="[PATTERN=]NAME",
        help=(
            "Attention backend of the layers whose names match the regular "
            "expression PATTERN (all if omitted), e.g. 'fa3' or "
            "'icl_block=fp8'. Repeat to combine; later flags win."
        ),
    )
    parser.add_argument(
        "--kv_cache_dtype",
        "--kv-cache-dtype",
        action="append",
        default=[],
        metavar="[PATTERN=]NAME",
        help=(
            "Key/value storage dtype of the layers whose names match "
            "PATTERN, e.g. 'icl_block=fp8_per_head'; 'none' keeps them "
            "unquantized. Repeat to combine; later flags win."
        ),
    )


def apply_attention(
    model: torch.nn.Module,
    attention_backend: Sequence[str],
    kv_cache_dtype: Sequence[str],
) -> None:
    """Apply attention flags to a model and print its layers per setting.

    Args:
        model: The model.
        attention_backend: The ``--attention_backend`` flags.
        kv_cache_dtype: The ``--kv_cache_dtype`` flags.
    """
    if not attention_backend and not kv_cache_dtype:
        return
    for rule in kv_cache_dtype:
        pattern, _, name = rule.rpartition("=")
        sdm.nn.set_kv_cache_dtype(
            model,
            kv_cache_dtype=None if name == "none" else name,
            pattern=pattern or None,
        )
    for rule in attention_backend:
        pattern, _, name = rule.rpartition("=")
        sdm.nn.set_attention_backend(
            model,
            backend=name,
            pattern=pattern or None,
        )
    layers = Counter(
        f"{type(layer.sdpa.backend).__name__}"
        f"+{type(layer.kv_cache_dtype).__name__}"
        for layer in model.modules()
        if isinstance(layer, sdm.nn.Attention)
    )
    print(f"[attention] {type(model).__name__} layers: {dict(layers)}")


def attention_label(
    attention_backend: Sequence[str],
    kv_cache_dtype: Sequence[str],
) -> str:
    """Return a path-safe label of attention flags, empty for none."""
    rules = [f"kv-{rule}" for rule in kv_cache_dtype]
    rules += [f"attn-{rule}" for rule in attention_backend]
    return re.sub(r"[^\w.=+-]", "", "+".join(rules))
