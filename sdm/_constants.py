# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from typing import Final

NaT: Final[int] = -9_223_372_036_854_775_808  # torch.iinfo(torch.int64).min
