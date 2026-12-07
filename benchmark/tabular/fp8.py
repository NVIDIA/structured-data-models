# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""When and how the tabular benchmarks run 8-bit attention."""

import sdm
from sdm.nn import SDPA
from sdm.nn.attention_backend import AttentionBackend

# Measured on an RTX PRO 6000 with KumoTabular-Large on TabArena and
# BeyondArena: 8-bit attention is faster from about 4,096 context rows and
# not faster below, regardless of the number of columns.
MIN_CONTEXT_ROWS = 4096

# The key/value cache dtype that each 8-bit attention backend reads.
KV_CACHE_DTYPES = {
    "fp8": {"icl": "fp8_per_head"},
    "sage": {"icl": "int8_key_fp8_value"},
}


def use_8bit_attention(context_rows: int) -> bool:
    """Whether 8-bit attention speeds up fitting and predicting on a table."""
    return context_rows >= MIN_CONTEXT_ROWS


# TODO: Support changing attention backend in-place.
def set_attention_backend(model: sdm.models.ICLModel, backend: str) -> None:
    """Runs the in-context attention of a model with ``backend``."""
    attention_backend = AttentionBackend.from_registry(backend)
    for name, module in model.named_modules():
        if isinstance(module, SDPA) and ".icl_block." in name:
            module.backend = attention_backend
