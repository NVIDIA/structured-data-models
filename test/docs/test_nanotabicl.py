# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
from runpy import run_path


def test_nanotabicl() -> None:
    path = Path(__file__).parents[2] / "docs/source/_tutorials/nanotabicl.py"
    out = run_path(str(path))["out"]
    assert out.size() == (64, 10)
    assert out.isfinite().all()
