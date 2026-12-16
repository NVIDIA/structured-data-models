# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Attention backends and their registry."""

from collections.abc import Mapping
from typing import TypeVar, cast

from sdm._attention.backends.base import AttentionBackend
from sdm._attention.backends.torch import TorchAttentionBackend
from sdm._attention.backends.fa3 import FlashAttention3Backend
from sdm._attention.backends.fp8 import FP8AttentionBackend
from sdm._attention.backends.fp8_query_scale import (
    FP8QueryScaleAttentionBackend,
)
from sdm._attention.backends.sage import SageAttentionBackend

__all__ = [
    "AttentionBackend",
    "TorchAttentionBackend",
    "FlashAttention3Backend",
    "FP8AttentionBackend",
    "FP8QueryScaleAttentionBackend",
    "SageAttentionBackend",
]

V = TypeVar("V")


def _uncached_backend(
    backend: str | AttentionBackend,
) -> str | AttentionBackend:
    source = (
        AttentionBackend._lookup(backend)
        if isinstance(backend, str)
        else backend
    )
    return source.uncached_backend or backend


def _resolve_backend(
    backend: V | None,
    backends: Mapping[str, str | AttentionBackend] | None,
) -> V | Mapping[str, str | AttentionBackend] | str:
    if backends is None:
        return "torch" if backend is None else backend
    if backend is not None:
        raise ValueError(
            "Pass only 'attention_backend' or 'attention_backends'"
        )
    return backends


def _per_group(
    value: V | Mapping[str, V],
    groups: tuple[str, ...],
    default: V,
) -> dict[str, V]:
    if not isinstance(value, Mapping):
        return dict.fromkeys(groups, value)
    unknown = set(value).difference(groups)
    if unknown:
        raise ValueError(
            f"Unknown attention layer groups {sorted(unknown)}. Valid groups "
            f"are {list(groups)}."
        )
    return {group: cast(V, value.get(group, default)) for group in groups}
