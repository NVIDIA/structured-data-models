# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""When the tabular benchmarks run FP8 attention."""

# FIXME: Placeholders until the RTX 5090 measurements land.
FP8_MIN_ROWS = 8192
FP8_MIN_ROWS_PER_COLUMN = 16


def use_fp8(rows: int, columns: int) -> bool:
    """Whether FP8 attention speeds up fitting and predicting on a table."""
    return rows >= FP8_MIN_ROWS + FP8_MIN_ROWS_PER_COLUMN * columns
