# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import importlib.util
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location(
    "check_required_imports",
    Path(__file__).resolve().parents[1] / "tools/check_required_imports.py",
)
assert _spec is not None
assert _spec.loader is not None
_checker = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_checker)


@pytest.mark.parametrize(
    "source",
    [
        "def f():\n    import torch as t\n",
        "if TYPE_CHECKING:\n    from torch import Tensor\n",
        "try:\n    import torch\nexcept ImportError:\n    pass\n",
        "if available:\n    import torch.nn\n",
        "class C:\n    import torch\n",
    ],
)
def test_rejects_conditional_required_imports(source: str) -> None:
    assert _checker.violations(source, {"torch"}) == [2]


def test_allows_module_imports_optional_imports_and_doc_examples() -> None:
    source = '''import torch
from torch import Tensor
def f():
    """Example: import torch"""
    import optional_package
'''
    assert _checker.violations(source, {"torch"}) == []


@pytest.mark.parametrize(
    ("source", "line"),
    [
        ('__import__("torch")', 1),
        ('import importlib as il\nil.import_module("torch.nn")', 2),
        ('from importlib import import_module as load\nload("torch")', 2),
    ],
)
def test_rejects_literal_dynamic_required_imports(
    source: str, line: int
) -> None:
    assert _checker.violations(source, {"torch"}) == [line]
