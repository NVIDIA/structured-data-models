# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Neural network modules for structured data models."""

from sdm.nn.rope import RotaryEmbedding
from sdm.nn.sinusoidal import SinusoidalEmbedding
from sdm.nn.mlp import ResidualMLP
from sdm.nn.glu import SwiGLU
from sdm.nn.softplus import SoftplusScale
from sdm.nn.rms_norm import RMSNorm
from sdm.nn.revin import RevIN
from sdm.nn.scaling import QueryScaling, QASSMax, LogScale, GatedLogScale
from sdm.cache import KVCacheDType, Unquantized, Float8PerHead
from sdm.nn.attention_backend import (
    AttentionBackend,
    TorchAttentionBackend,
    FlashAttention3Backend,
    FP8AttentionBackend,
)
from sdm.nn.attention import (
    SDPA,
    Attention,
    TransformerBlock,
    set_attention_backend,
    set_kv_cache_dtype,
)
from sdm.nn.set_transformer import InducedTransformerBlock


__all__ = [
    "RotaryEmbedding",
    "SinusoidalEmbedding",
    "ResidualMLP",
    "SwiGLU",
    "SoftplusScale",
    "RMSNorm",
    "RevIN",
    "QueryScaling",
    "QASSMax",
    "LogScale",
    "GatedLogScale",
    "KVCacheDType",
    "Unquantized",
    "Float8PerHead",
    "AttentionBackend",
    "TorchAttentionBackend",
    "FlashAttention3Backend",
    "FP8AttentionBackend",
    "SDPA",
    "Attention",
    "TransformerBlock",
    "InducedTransformerBlock",
    "set_attention_backend",
    "set_kv_cache_dtype",
]
