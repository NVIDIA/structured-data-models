# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""When the tabular benchmarks run FP8 attention."""

# Measured on an RTX 5090 with KumoTabular large and TabICLv2: FP8 made fit and
# predict 2-17% faster from 8,192 training rows up to 100 columns, and was not
# faster with fewer rows or with 500 columns.
FP8_MIN_ROWS = 8192
FP8_MAX_COLUMNS = 100


def use_fp8(rows: int, columns: int) -> bool:
    """Whether FP8 attention speeds up fitting and predicting on a table."""
    return rows >= FP8_MIN_ROWS and columns <= FP8_MAX_COLUMNS
