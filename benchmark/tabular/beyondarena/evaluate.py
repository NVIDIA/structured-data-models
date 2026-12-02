# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

r"""Evaluate SDM tabular model results on BeyondArena."""

from dataclasses import replace
from pathlib import Path

from tabarena.contexts import BeyondArenaContext
from tabarena.end_to_end import EndToEnd
from tabarena.models import MethodMetadata

from benchmark.tabular.model import MODEL_CONFIGS

benchmark_dir = Path(__file__).parent.parent
result_root = benchmark_dir / "beyondarena_out"
output_root = benchmark_dir / "beyondarena_evals"

runs = []
for model_config in MODEL_CONFIGS.values():
    # Runs with non-default attention are named "<name>-<attention>":
    variants = [model_config] + [
        replace(
            model_config,
            attention=path.name.removeprefix(f"{model_config.name}-"),
        )
        for path in sorted(result_root.glob(f"{model_config.name}-*"))
    ]
    for variant in variants:
        result_dir = result_root / variant.run_name / "outer_model"
        if next(result_dir.rglob("results.pkl"), None) is not None:
            runs.append((variant, result_dir))

if not runs:
    raise FileNotFoundError(
        f"No BeyondArena results found under {result_root}"
    )

base_context = BeyondArenaContext()
methods = []
for model_config, result_dir in runs:
    output_dir = output_root / model_config.run_name
    output_dir.mkdir(parents=True, exist_ok=True)

    method_metadata = MethodMetadata.baseline(
        method=model_config.beyondarena_method_name,
        compute="gpu",
        artifact_dir=output_dir / "artifacts",
    )
    processed = EndToEnd.from_path_raw(
        path_raw=result_dir,
        method_metadata=method_metadata,
        task_metadata=base_context.task_metadata_collection,
        name_suffix=model_config.suffix or None,
        backend="native",
    )
    results = processed.get_results(new_result_prefix="[SDM] ")
    results.to_csv(
        output_dir / "method_results_per_split.csv",
        index=False,
    )
    methods.extend(
        processed.to_method_metadata_lst(new_result_prefix="[SDM] ")
    )

context = BeyondArenaContext.from_new_methods(methods)
leaderboard = context.compare(
    output_dir=output_root,
    only_valid_tasks=[method.method for method in methods],
)
website = context.leaderboard_to_website_format(leaderboard)
print(website.to_string(index=False))
