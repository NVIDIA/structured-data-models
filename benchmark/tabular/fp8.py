# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""When and how the tabular benchmarks run FP8 attention."""

import sdm
from sdm.nn import SDPA
from sdm.nn.attention_backend import AttentionBackend

# Measured on an RTX 5090 with KumoTabular large and TabICLv2: FP8 made fit and
# predict 2-17% faster from 8,192 training rows up to 100 columns, and was not
# faster with fewer rows or with 500 columns.
FP8_MIN_ROWS = 8192
FP8_MAX_COLUMNS = 100


def use_fp8(rows: int, columns: int) -> bool:
    """Whether FP8 attention speeds up fitting and predicting on a table."""
    return rows >= FP8_MIN_ROWS and columns <= FP8_MAX_COLUMNS


# The K/V cache dtypes, by layer group, that each quantized backend reads.
KV_CACHE_DTYPES = {
    "fp8": {"icl": "fp8_per_head"},
    "int8": {"icl": "int8_fp8"},
}


# TODO: Support changing attention backend in-place.
def set_fp8_attention(
    model: sdm.models.ICLModel,
    fp8: bool,
    backend_name: str = "fp8",
) -> None:
    """Runs the in-context attention of a model quantized or in 16-bit."""
    backend = AttentionBackend.from_registry(backend_name if fp8 else "torch")
    for name, module in model.named_modules():
        if isinstance(module, SDPA) and ".icl_block." in name:
            module.backend = backend
