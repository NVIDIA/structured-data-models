# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run pre-registered text ablations in independent repositories."""

import argparse
import hashlib
import io
import json
import os
import shutil
import subprocess
import tarfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def command(args: list[str], cwd: Path) -> bytes:
    """Run a checked command in the selected repository."""
    return subprocess.check_output(args, cwd=cwd, stderr=subprocess.STDOUT)


def prepare(output: Path, python: str) -> None:
    """Create independent repositories with identical code manifests."""
    plan = json.loads((HERE / "plan.json").read_text())
    output.mkdir(parents=True, exist_ok=False)
    archive = command(["git", "archive", plan["base"]], ROOT)
    manifest = []
    for number, condition in enumerate(plan["order"]):
        run = output / f"run-{number:02d}"
        repo = run / "repo"
        repo.mkdir(parents=True)
        with tarfile.open(fileobj=io.BytesIO(archive)) as bundle:
            bundle.extractall(repo, filter="data")
        if condition != "A":
            # Do not follow CLAUDE.md or the .claude/skills alias.
            for path in sorted(repo.rglob("*"), reverse=True):
                if path.is_symlink() or (
                    path.is_file()
                    and (
                        path.suffix in {".md", ".mdc", ".rst"}
                        or path.name == ".coderabbit.yaml"
                        or ".agents" in path.parts
                        or "skills" in path.parts
                    )
                ):
                    path.unlink()
            text_file = "domain.txt" if condition == "B" else "minimal.txt"
            (repo / "AGENTS.md").write_text((HERE / text_file).read_text())
        command(["git", "init", "-q"], repo)
        command(["git", "add", "."], repo)
        command(
            [
                "git",
                "-c",
                "user.name=Guidance evaluation",
                "-c",
                "user.email=eval@localhost",
                "commit",
                "-qm",
                "Baseline",
            ],
            repo,
        )
        child_user = run / "user"
        child_codex = run / "codex"
        child_user.mkdir()
        child_codex.mkdir()
        (child_codex / "auth.json").symlink_to(
            Path(os.environ.get("CODEX_HOME", str(Path.home() / ".codex")))
            / "auth.json"
        )
        code = {
            str(p.relative_to(repo)): hashlib.sha256(
                p.read_bytes()
            ).hexdigest()
            for p in repo.rglob("*")
            if p.is_file()
            and not p.is_symlink()
            and ".git" not in p.parts
            and p.suffix not in {".md", ".mdc", ".rst"}
            and p.name != ".coderabbit.yaml"
            and ".agents" not in p.parts
            and "skills" not in p.parts
        }
        text = {
            str(p.relative_to(repo)): hashlib.sha256(
                p.read_bytes()
            ).hexdigest()
            for p in repo.rglob("*")
            if p.is_file()
            and not p.is_symlink()
            and ".git" not in p.parts
            and str(p.relative_to(repo)) not in code
        }
        manifest.append(
            {
                "id": run.name,
                "condition": condition,
                "code": code,
                "text": text,
            }
        )
    assert all(m["code"] == manifest[0]["code"] for m in manifest)
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2))
    (output / "plan.json").write_text(json.dumps(plan, indent=2))
    (output / "plan.sha256").write_text(
        hashlib.sha256((HERE / "plan.json").read_bytes()).hexdigest() + "\n"
    )
    (output / "python.txt").write_text(python)


def execute(run: Path, plan: dict, python: str) -> None:
    """Run one fresh implementation and preserve its transcript and diff."""
    env = dict(os.environ)
    env.update(HOME=str(run / "user"), CODEX_HOME=str(run / "codex"))
    env["PATH"] = str(Path(python).parent) + os.pathsep + env["PATH"]
    args = [
        shutil.which("codex"),
        "exec",
        "--ignore-user-config",
        "--ignore-rules",
        "--json",
        "-s",
        "workspace-write",
        "-c",
        'approval_policy="never"',
        "-c",
        "features.apps=false",
        "-c",
        "features.plugins=false",
        "-c",
        "skills.bundled.enabled=false",
        "-C",
        str(run / "repo"),
        plan["task_prompt"].format(python=python),
    ]
    (run / "invocation.json").write_text(json.dumps(args, indent=2))
    try:
        with (
            (run / "events.jsonl").open("w") as stdout,
            (run / "stderr.txt").open("w") as stderr,
        ):
            result = subprocess.run(
                args,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=stdout,
                stderr=stderr,
                timeout=plan["budget"]["wall_seconds_per_run"],
            )
        status = {"exit_code": result.returncode}
    except subprocess.TimeoutExpired:
        status = {"timeout": True}
    (run / "status.json").write_text(json.dumps(status))
    command(["git", "add", "-N", "."], run / "repo")
    diff = command(
        ["git", "diff", "--no-ext-diff", "--no-color"], run / "repo"
    )
    (run / "changes.diff").write_bytes(diff)


def main() -> None:
    """Prepare and execute the registered ablation conditions."""
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--python", required=True)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    prepare(args.output, args.python)
    if args.prepare_only:
        return
    plan = json.loads((HERE / "plan.json").read_text())
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = [
            pool.submit(execute, run, plan, args.python)
            for run in sorted(args.output.glob("run-*"))
        ]
        for future in futures:
            future.result()


if __name__ == "__main__":
    main()
