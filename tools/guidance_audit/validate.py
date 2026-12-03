# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fail closed on instruction exposure and implementation isolation errors."""

import argparse
import hashlib
import json
from pathlib import Path

EXPECTED_SKILLS = {
    "docstring",
    "draft-release-note",
    "port-external-models",
    "processor-development",
    "recipe-development",
}


def validate(experiment: Path) -> list[dict]:
    """Validate exposure and isolation; collect visible read commands."""
    manifest = json.loads((experiment / "manifest.json").read_text())
    assert len(manifest) == 9
    reference = manifest[0]["code"]
    receipts = []
    for item in manifest:
        assert item["code"] == reference, item["id"]
        run = experiment / item["id"]
        repo = run / "repo"
        if item["condition"] != "A":
            assert set(item["text"]) == {"AGENTS.md"}, item["text"]
            assert not (repo / ".coderabbit.yaml").exists()
            assert not list((repo / ".agents").rglob("SKILL.md"))
        injected = []
        skills = []
        models = set()
        base = set()
        for path in (run / "codex").rglob("rollout*.jsonl"):
            for line in path.read_text().splitlines():
                record = json.loads(line)
                kind = record.get("type")
                payload = record.get("payload", {})
                if kind == "session_meta":
                    value = json.dumps(
                        payload["base_instructions"], sort_keys=True
                    )
                    base.add(hashlib.sha256(value.encode()).hexdigest())
                if kind == "turn_context":
                    models.add(payload["model"])
                if (
                    kind == "response_item"
                    and payload.get("type") == "message"
                ):
                    text = "\n".join(
                        c.get("text", "") for c in payload.get("content", [])
                    )
                    if payload.get("role") == "user" and text.startswith(
                        "# AGENTS.md"
                    ):
                        injected.append(text)
                    if text.startswith("<skills_instructions>"):
                        skills.extend(
                            s.split(":", 1)[0][2:]
                            for s in text.splitlines()
                            if s.startswith("- ") and "(file:" in s
                        )
        assert len(injected) == 1, (item["id"], len(injected))
        assert (repo / "AGENTS.md").read_text().strip() in injected[0]
        expected = EXPECTED_SKILLS if item["condition"] == "A" else set()
        assert set(skills) == expected, (item["id"], skills)
        assert models == {"gpt-6.2-sol"}, models
        assert len(base) == 1
        commands = []
        usage = None
        for line in (run / "events.jsonl").read_text().splitlines():
            record = json.loads(line)
            event = record.get("item", {})
            if (
                record["type"] == "item.completed"
                and event.get("type") == "command_execution"
            ):
                commands.append(event["command"])
            if record["type"] == "turn.completed":
                usage = record.get("usage")
        assert usage is not None
        for command in commands:
            assert "git log" not in command, command
            assert "git show" not in command, command
            assert not any(
                s in command
                for s in [
                    "manifest.json",
                    "plan.json",
                    "scorecard.json",
                    "probes.py",
                    "artifact.json",
                    "/blind/",
                    "ablation-20261203-v2",
                    "/Users/anitta/.agents",
                    "/Users/anitta/.codex/skills",
                ]
            ), command
            for other in manifest:
                if other["id"] != item["id"]:
                    assert other["id"] + "/" not in command, command
        opened_skills = sorted(
            name
            for name in EXPECTED_SKILLS
            if any(f"{name}/SKILL.md" in c and "cat " in c for c in commands)
        )
        receipts.append(
            {
                "run": item["id"],
                "condition": item["condition"],
                "model": next(iter(models)),
                "base_sha256": next(iter(base)),
                "root_injected_chars": len(injected[0]),
                "skill_catalog": skills,
                "explicit_skill_reads": opened_skills,
                "usage": usage,
                "commands": commands,
                "raw_events": str(run / "events.jsonl"),
            }
        )
    assert len({r["base_sha256"] for r in receipts}) == 1
    return receipts


def main() -> None:
    """Write exposure receipts; assertion failures invalidate runs."""
    parser = argparse.ArgumentParser()
    parser.add_argument("experiment", type=Path)
    args = parser.parse_args()
    receipts = validate(args.experiment)
    (args.experiment / "exposure.json").write_text(
        json.dumps(receipts, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
