# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Inventory instructions without following aliases or scanning builds."""

import argparse
import csv
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

EXCLUDED = {
    ".git",
    ".venv",
    "build",
    "dist",
    ".pytest_cache",
    ".ruff_cache",
    "__pycache__",
    "node_modules",
    "third_party",
}


def classify(text: str, section: str, path: str) -> tuple[str, str, str]:
    """Classify a claim conservatively, preserving unsupported candidates."""
    lower = text.lower()
    if path.startswith("design/") or path in {
        "KV_CACHE_REFACTOR.md",
        "PR_STACK.md",
    }:
        return (
            "judgment",
            (
                "untracked proposal: verify against implementation before "
                "adoption"
            ),
            "inventory-only; preserve original checkout",
        )
    if path == "AGENTS.md" and section == "Project Structure":
        return ("restates", "sdm/ package tree", "delete duplicate map")
    if (
        "pre-commit" in lower
        or "uvx ruff check" in lower
        or "test execution via" in lower
    ):
        return (
            "restates",
            ".pre-commit-config.yaml; .github/workflows/test.yml",
            "delete duplicated command/check description",
        )
    if "required at runtime" in lower or (
        "module scope" in lower and "dependencies" in lower
    ):
        return (
            "enforceable",
            "tools/check_required_imports.py; test/test_required_imports.py",
            "enforced for static imports; remove prose for covered rule",
        )
    if (
        "typed at function" in lower
        or "typed function and method boundaries" in lower
    ):
        return (
            "enforceable",
            (
                "pyproject.toml: Ruff ANN (except Any and Triton pointer "
                "arguments)"
            ),
            "enforced; delete prose",
        )
    if "else` after" in lower or "else after" in lower:
        return (
            "enforceable",
            "pyproject.toml: Ruff RET505-508",
            "enforced; delete prose",
        )
    if "hard line wrap" in lower or "google-style docstrings" in lower:
        return (
            "enforceable",
            ".pre-commit-config.yaml: mdformat; pyproject.toml: pydocstyle",
            "format portion enforced; semantic remainder needs judgment",
        )
    if "every public class and function has a docstring" in lower:
        return (
            "enforceable",
            (
                "pyproject.toml: Ruff D101-103; Args section existence not "
                "checked"
            ),
            "partly enforced; do not claim Args existence is checked",
        )
    if "arbitrary leading batch dimensions" in lower:
        return (
            "enforceable",
            (
                "test/processing/test_contract.py:test_numerical_processors"
                "_keep_batches_independent"
            ),
            (
                "covered for four numerical processors; extend registry "
                "before blanket deletion"
            ),
        )
    if (
        "register new processors" in lower
        or "processor contract tests" in lower
    ):
        return (
            "enforceable",
            (
                "test/processing/test_contract.py:test_all_public_processor"
                "s_have_contract_cases"
            ),
            "enforced; remove repeated registration reminder",
        )
    if "intersphinx_mapping" in text:
        return (
            "restates",
            "docs/source/conf.py:intersphinx_mapping",
            "delete duplicate inventory; preserve usage explanation",
        )
    if lower.lstrip("`").startswith("iclmodel._forward` takes"):
        return (
            "restates",
            "sdm/models/base.py:ICLModel._forward",
            "delete duplicate signature",
        )
    if "backslashes" in lower and 'r"""' in text:
        return (
            "enforceable",
            "pyproject.toml: Ruff D301",
            "enforced; delete prose",
        )
    if any(
        value in lower
        for value in [
            "module-level docstrings to individual",
            "keyword arguments in multi-line",
            "document public constructor parameters",
            "keep each bullet or numbered",
        ]
    ):
        return (
            "enforceable",
            "requires a check or formatter coverage review",
            "candidate conversion; do not imply complete enforcement",
        )
    if (
        path == "AGENTS.md"
        and section == "Core Design Principles"
        and ("module scope" in lower or "guarded imports" in lower)
    ):
        return (
            "enforceable",
            "tools/check_required_imports.py",
            "Static/literal imports checked; computed imports unproved",
        )
    # These structural requirements still need complete checks.
    if any(
        s in lower
        for s in [
            "required structure",
            "contents links match",
            "no unused wrappers",
            "every public parameter",
            "kwargs",
            "raw string",
            "kwargs",
            "args:` section",
        ]
    ):
        return (
            "enforceable",
            "no complete check implemented",
            (
                "candidate conversion; retain until enforced or valid "
                "ablation rejects bundle"
            ),
        )
    return (
        "judgment",
        "requires task context, semantic review or an external reference",
        "candidate for concise retention; not evidence of empirical benefit",
    )


def blocks(text: str) -> list[tuple[int, str, str]]:
    """Extract prose units with source locations, excluding code fences."""
    result = []
    section = ""
    current: list[str] = []
    start = 1
    fence = False
    frontmatter = text.startswith("---\n")

    def flush() -> None:
        if current:
            paragraph = " ".join(current)
            # Sentence units; abbreviations may require review.
            for sentence in re.split(r"(?<=[.!?])\s+(?=[A-Z])", paragraph):
                result.append((start, section, sentence))
            current.clear()

    for number, line in enumerate(text.splitlines(), 1):
        if frontmatter:
            if number > 1 and line == "---":
                frontmatter = False
            continue
        if line.lstrip().startswith(("```", "~~~")):
            flush()
            fence = not fence
            continue
        if fence:
            continue
        if line.startswith("#"):
            flush()
            section = line.lstrip("# ").strip()
            continue
        bullet = re.match(r"^\s*(?:[-*]|\d+\.)\s+", line)
        if not line.strip() or bullet:
            flush()
        if line.strip():
            if not current:
                start = number
            current.append(re.sub(r"^\s*(?:[-*]|\d+\.)\s+", "", line.strip()))
    flush()
    return result


def yaml_blocks(text: str) -> list[tuple[int, str, str]]:
    """Extract folded instruction strings, excluding executable YAML fields."""
    lines = text.splitlines()
    result = []
    for index, line in enumerate(lines):
        if not re.match(r"\s*(?:tone_)?instructions: >-?", line):
            continue
        indent = len(line) - len(line.lstrip())
        content = []
        for following in lines[index + 1 :]:
            if (
                following.strip()
                and len(following) - len(following.lstrip()) <= indent
            ):
                break
            content.append(following.strip())
        for _, section, claim in blocks(" ".join(content)):
            result.append((index + 2, section, claim))
    return result


def main() -> None:
    """Write the source inventory and claim-level triage artifacts."""
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    root = args.source.resolve()
    tracked = set(
        subprocess.check_output(["git", "ls-files", "-z"], cwd=root)
        .decode()
        .split("\0")
    )
    files = []
    claims = []
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root)
        if any(
            p in EXCLUDED or p.endswith(".egg-info") for p in relative.parts
        ):
            continue
        name = str(relative)
        if "tools/guidance_audit" in name:
            continue
        if path.is_symlink():
            if path.name in {"CLAUDE.md", "skills"}:
                files.append(
                    {
                        "path": name,
                        "bytes": path.lstat().st_size,
                        "tracked": name in tracked,
                        "kind": "alias",
                        "target": str(path.readlink()),
                    }
                )
            continue
        if not path.is_file() or not (
            path.suffix in {".md", ".mdc", ".rst", ".rules"}
            or path.name
            in {".cursorrules", ".windsurfrules", ".coderabbit.yaml"}
            or (".agents" in relative.parts and path.suffix == ".yaml")
        ):
            continue
        data = path.read_bytes()
        agent = (
            path.name
            in {
                "AGENTS.md",
                ".coderabbit.yaml",
                ".cursorrules",
                ".windsurfrules",
            }
            or ".agents" in relative.parts
            or ".cursor" in relative.parts
            or relative.parts[:2] == (".github", "PULL_REQUEST_TEMPLATE")
            or path.name == "SKILL.md"
            or relative.parts[0] == "design"
            or name in {"KV_CACHE_REFACTOR.md", "PR_STACK.md"}
        )
        files.append(
            {
                "path": name,
                "bytes": len(data),
                "tracked": name in tracked,
                "kind": "agent-facing" if agent else "reader/reference",
                "sha256": hashlib.sha256(data).hexdigest(),
            }
        )
        if agent:
            units = (
                yaml_blocks(data.decode())
                if path.suffix == ".yaml"
                else blocks(data.decode())
            )
            for line, section, claim in units:
                category, evidence, disposition = classify(
                    claim, section, name
                )
                claims.append(
                    {
                        "path": name,
                        "line": line,
                        "section": section,
                        "claim": claim,
                        "class": category,
                        "evidence": evidence,
                        "disposition": disposition,
                    }
                )
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "inventory.json").write_text(
        json.dumps(files, indent=2) + "\n"
    )
    (args.output / "claims.json").write_text(
        json.dumps(claims, indent=2) + "\n"
    )
    with (args.output / "inventory.csv").open("w") as f:
        writer = csv.DictWriter(
            f,
            lineterminator="\n",
            fieldnames=[
                "path",
                "bytes",
                "tracked",
                "kind",
                "target",
                "sha256",
            ],
        )
        writer.writeheader()
        writer.writerows(files)
    sys.stdout.write(
        json.dumps(
            {
                "files": len(files),
                "bytes": sum(f["bytes"] for f in files),
                "claim_units": len(claims),
                "classes": {
                    c: sum(x["class"] == c for x in claims)
                    for c in ["restates", "enforceable", "judgment"]
                },
            }
        )
    )


if __name__ == "__main__":
    main()
