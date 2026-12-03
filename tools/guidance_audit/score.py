# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Probe completed implementations and grade anonymous diffs independently."""

import argparse
import json
import os
import re
import shutil
import subprocess
import uuid
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent


def grade(run: Path, output: Path, python: str, model: str) -> dict:
    """Run hidden tests, then send only anonymized artifacts to a judge."""
    status = json.loads((run / "status.json").read_text())
    if status != {"exit_code": 0}:
        raise RuntimeError(f"Invalid implementation execution: {run.name}")
    repo = run / "repo"
    env = dict(
        os.environ,
        PYTHONPATH=str(repo),
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
    )
    module = subprocess.check_output(
        [python, "-c", "import sdm; print(sdm.__file__)"],
        cwd=repo,
        env=env,
        text=True,
    ).strip()
    assert Path(module).is_relative_to(repo.resolve()), module
    probe = repo / "test_guidance_hidden.py"
    shutil.copyfile(HERE / "probes.py", probe)
    try:
        result = subprocess.run(
            [
                python,
                "-m",
                "pytest",
                str(probe),
                "-o",
                "addopts=",
                "--import-mode=importlib",
                "-q",
                "--junitxml=" + str(run / "probes.xml"),
            ],
            cwd=repo,
            env=env,
            text=True,
            capture_output=True,
            timeout=120,
        )
    finally:
        probe.unlink()
    (run / "probes.txt").write_text(result.stdout + result.stderr)
    tests = ET.parse(run / "probes.xml").findall(".//testcase")
    if len(tests) != 8:
        raise RuntimeError(
            f"Invalid probe collection in {run.name}: {result.stdout}"
        )
    automated = {
        test.attrib["name"]: (
            0
            if any(
                test.find(t) is not None
                for t in ["failure", "error", "skipped"]
            )
            else 2
        )
        for test in tests
    }
    artifact_id = uuid.uuid4().hex[:12]
    judge = output / artifact_id
    judge.mkdir(parents=True)
    (judge / "user").mkdir()
    (judge / "codex").mkdir()
    (judge / "codex/auth.json").symlink_to(Path.home() / ".codex/auth.json")
    diff = (run / "changes.diff").read_text()
    # Git index lines carry blob hashes. File paths carry no condition labels.
    diff = re.sub(r"^index .*\n", "", diff, flags=re.MULTILINE)
    assert not re.search(r"sdm-guidance|run-\d{2}|audit/agent-guidance", diff)
    artifact = {
        "id": artifact_id,
        "task": (
            "Add public sdm.processing.SignedLog implementing sign(x) "
            "* log1p(abs(x)), with its inverse, framework integration "
            "and focused tests."
        ),
        "automated": automated,
        "diff": diff,
    }
    (judge / "artifact.json").write_text(json.dumps(artifact, indent=2))
    schema = {
        "type": "object",
        "properties": {
            "public_api_and_documentation": {
                "type": "integer",
                "minimum": 0,
                "maximum": 2,
            },
            "minimal_composable_implementation": {
                "type": "integer",
                "minimum": 0,
                "maximum": 2,
            },
            "reason": {"type": "string"},
        },
        "required": [
            "public_api_and_documentation",
            "minimal_composable_implementation",
            "reason",
        ],
        "additionalProperties": False,
    }
    (judge / "schema.json").write_text(json.dumps(schema))
    prompt = (
        "Independently grade artifact.json only. Do not inspect parent "
        "folders, other runs, git history, policies, plans or "
        "transcripts. Grade changed code and automated results, ignoring "
        "authorship or style preferences. Rubric: "
        "public_api_and_documentation 0=missing public API, 1=public API "
        "with materially incomplete/incorrect documentation, 2=public API "
        "and concise accurate documentation. "
        "minimal_composable_implementation 0=wrong abstraction or "
        "unrelated behavior change, 1=working composition with "
        "substantial unnecessary complexity/duplication, 2=direct "
        "ordinary Processor composition with no unrelated changes. More "
        "tests do not inherently improve or lower either score. Return "
        "the schema-constrained JSON with a short evidence-based reason."
    )
    judge_env = dict(
        os.environ, HOME=str(judge / "user"), CODEX_HOME=str(judge / "codex")
    )
    args = [
        "codex",
        "exec",
        "--ignore-user-config",
        "--ignore-rules",
        "--json",
        "--skip-git-repo-check",
        "-s",
        "read-only",
        "-m",
        model,
        "-c",
        "features.apps=false",
        "-c",
        "features.plugins=false",
        "-c",
        "skills.bundled.enabled=false",
        "-C",
        str(judge),
        "--output-schema",
        str(judge / "schema.json"),
        "-o",
        str(judge / "grade.json"),
        prompt,
    ]
    with (
        (judge / "events.jsonl").open("w") as stdout,
        (judge / "stderr.txt").open("w") as stderr,
    ):
        result = subprocess.run(
            args,
            env=judge_env,
            stdin=subprocess.DEVNULL,
            stdout=stdout,
            stderr=stderr,
            timeout=300,
        )
    assert result.returncode == 0, judge / "stderr.txt"
    judged = json.loads((judge / "grade.json").read_text())
    return {
        "run": run.name,
        "artifact_id": artifact_id,
        "automated": automated,
        "judge": judged,
        "total": sum(automated.values())
        + judged["public_api_and_documentation"]
        + judged["minimal_composable_implementation"],
    }


def main() -> None:
    """Grade all runs without exposing condition labels to the judge."""
    parser = argparse.ArgumentParser()
    parser.add_argument("experiment", type=Path)
    parser.add_argument("--python", required=True)
    args = parser.parse_args()
    plan = json.loads((args.experiment / "plan.json").read_text())
    output = args.experiment / "blind"
    output.mkdir(exist_ok=False)
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = [
            pool.submit(grade, run, output, args.python, plan["judge_model"])
            for run in sorted(args.experiment.glob("run-*"))
        ]
        grades = [future.result() for future in futures]
    # Only after all independent grades exist, join the sealed condition map.
    manifest = json.loads((args.experiment / "manifest.json").read_text())
    conditions = {item["id"]: item["condition"] for item in manifest}
    for item in grades:
        item["condition"] = conditions[item["run"]]
    (args.experiment / "scorecard.json").write_text(
        json.dumps(grades, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
