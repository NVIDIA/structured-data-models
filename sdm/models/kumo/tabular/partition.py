# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from dataclasses import dataclass

from torch import Tensor

from sdm.processing.execution import MemberContext


@dataclass
class PreparedContext:
    """One estimator's local context rows and global column means."""

    context: MemberContext
    context_rows: int
    mean: Tensor
