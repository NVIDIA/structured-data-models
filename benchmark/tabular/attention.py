# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Attention flags shared by the tabular benchmarks."""

import argparse
from typing import Any


def add_attention_args(parser: argparse.ArgumentParser) -> None:
    """Add the ``--attention_backend`` and ``--kv_cache_dtype`` flags."""
    parser.add_argument(
        "--attention_backend",
        action="append",
        metavar="[GROUP=]NAME",
        help=(
            "Attention backend of every layer, or of one layer group with "
            "GROUP=NAME; repeat for several groups."
        ),
    )
    parser.add_argument(
        "--kv_cache_dtype",
        help=(
            "Storage dtype of keys and values cached by fit(), e.g., "
            "fp8_per_head."
        ),
    )


def attention_flags(args: argparse.Namespace) -> dict[str, str]:
    """The set attention flags as strings, for configs and run names."""
    flags = {}
    if args.attention_backend is not None:
        flags["attention_backend"] = ",".join(args.attention_backend)
    if args.kv_cache_dtype is not None:
        flags["kv_cache_dtype"] = args.kv_cache_dtype
    return flags


def parse_attention_backend(flag: str) -> Any:
    """Convert an ``attention_backend`` flag value to the models' argument."""
    if "=" not in flag:
        return flag
    return {
        group: name
        for group, _, name in (item.partition("=") for item in flag.split(","))
    }
