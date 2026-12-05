# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""When and how the tabular benchmarks run 8-bit attention."""

import sdm
from sdm.nn import SDPA
from sdm.nn.attention_backend import AttentionBackend

# Measured for FP8 on an RTX 5090 with KumoTabular large and TabICLv2: FP8 made
# fit and predict 2-17% faster from 8,192 training rows up to 100 columns, and
# was not faster with fewer rows or with 500 columns. Sage uses the same gate.
FP8_MIN_ROWS = 8192
FP8_MAX_COLUMNS = 100
# The key/value cache dtype that each 8-bit attention backend reads.
KV_CACHE_DTYPES = {
    "fp8": {"icl": "fp8_per_head"},
    "sage": {"icl": "int8_key_fp8_value"},
}


def use_fp8(rows: int, columns: int) -> bool:
    """Whether 8-bit attention speeds up fitting and predicting on a table."""
    return rows >= FP8_MIN_ROWS and columns <= FP8_MAX_COLUMNS


# TODO: Support changing attention backend in-place.
def set_attention_backend(model: sdm.models.ICLModel, backend: str) -> None:
    """Runs the in-context attention of a model with ``backend``."""
    attention_backend = AttentionBackend.from_registry(backend)
    for name, module in model.named_modules():
        if isinstance(module, SDPA) and ".icl_block." in name:
            module.backend = attention_backend
