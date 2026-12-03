# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Require unconditional module imports for declared runtime dependencies."""

import ast
import re
import sys
import tomllib
from pathlib import Path


def violations(source: str, required: set[str]) -> list[int]:
    """Return lines importing required packages outside the module body."""
    tree = ast.parse(source)
    unconditional = {id(node) for node in tree.body}
    importlib_names = {"importlib"}
    dynamic_names = {"__import__"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            importlib_names.update(
                alias.asname or alias.name
                for alias in node.names
                if alias.name == "importlib"
            )
        elif isinstance(node, ast.ImportFrom) and node.module == "importlib":
            dynamic_names.update(
                alias.asname or alias.name
                for alias in node.names
                if alias.name == "import_module"
            )
    lines = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and node.args:
            function = node.func
            dynamic = (
                isinstance(function, ast.Name) and function.id in dynamic_names
            ) or (
                isinstance(function, ast.Attribute)
                and function.attr == "import_module"
                and isinstance(function.value, ast.Name)
                and function.value.id in importlib_names
            )
            module = node.args[0]
            if (
                dynamic
                and isinstance(module, ast.Constant)
                and isinstance(module.value, str)
                and module.value.split(".")[0] in required
            ):
                lines.append(node.lineno)
        if isinstance(node, ast.Import):
            modules = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            modules = [node.module or ""]
        else:
            continue
        if id(node) not in unconditional and any(
            module.split(".")[0] in required for module in modules
        ):
            lines.append(node.lineno)
    return sorted(lines)


def main() -> int:
    """Check package imports without importing SDM or its dependencies."""
    root = Path(__file__).resolve().parents[1]
    config = tomllib.loads((root / "pyproject.toml").read_text())
    # Current required distributions have matching Python package names.
    required = {
        re.split(r"[\s\[<>=!~;]", dependency)[0].replace("-", "_")
        for dependency in config["project"]["dependencies"]
    }
    failed = False
    for path in sorted((root / "sdm").rglob("*.py")):
        for line in violations(path.read_text(), required):
            sys.stdout.write(
                f"{path.relative_to(root)}:{line}: required dependency "
                "must be imported unconditionally at module scope\n"
            )
            failed = True
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
