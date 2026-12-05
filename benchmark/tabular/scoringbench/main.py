# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import argparse
import importlib
import sys
from functools import partial
from pathlib import Path
from typing import Any

BENCHMARK_DIR = Path(__file__).parent.parent
MODEL_NAMES = (
    "tabiclv2",
    "kumo-tabular-small",
    "kumo-tabular-medium",
    "kumo-tabular-large",
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scoringbench-path",
        type=Path,
        required=True,
        help="Path to the pinned ScoringBench checkout.",
    )
    parser.add_argument(
        "--model",
        choices=MODEL_NAMES,
        default="kumo-tabular-large",
    )
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--dataset")
    selection.add_argument("--dataset-index", "--dataset_index", type=int)
    parser.add_argument("--lite", action="store_true")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--sample-size", "--sample_size", type=int)
    parser.add_argument("--n-repeats-cv", "--n_repeats_cv", type=int)
    parser.add_argument("--batch-size", "--batch_size", type=int)
    parser.add_argument(
        "--compile",
        action="store_true",
        help="Compile predictions in an untimed warm-up.",
    )
    parser.add_argument(
        "--finetune",
        action="store_true",
        help="Full fine-tune the model on each dataset's training split.",
    )
    parser.add_argument("--finetune-epochs", "--finetune_epochs", type=int)
    parser.add_argument(
        "--finetune-iters-per-epoch",
        "--finetune_iters_per_epoch",
        type=int,
    )
    parser.add_argument("--finetune-lr", "--finetune_lr", type=float)
    parser.add_argument(
        "--finetune-train-size",
        "--finetune_train_size",
        type=int,
    )
    parser.add_argument(
        "--finetune-context-frac",
        "--finetune_context_frac",
        type=float,
    )
    parser.add_argument(
        "--finetune-val-frac",
        "--finetune_val_frac",
        type=float,
    )
    parser.add_argument(
        "--output-dir",
        "--output_dir",
        type=Path,
        default=BENCHMARK_DIR / "scoringbench_out" / "univariate",
    )
    return parser


def _add_source_path(path: Path) -> None:
    path = path.resolve()
    if not (path / "scoringbench" / "univariate").is_dir():
        raise FileNotFoundError(f"ScoringBench checkout not found at {path}")
    sys.path.insert(0, str(path))


def _select_datasets(
    datasets: list[dict[str, Any]],
    *,
    name: str | None,
    index: int | None,
) -> list[dict[str, Any]]:
    if name is not None:
        selected = [dataset for dataset in datasets if dataset["name"] == name]
        if not selected:
            raise ValueError(f"Unknown ScoringBench dataset: {name!r}")
        return selected
    if index is None:
        return datasets
    if index < 0 or index >= len(datasets):
        raise IndexError(
            f"Dataset index {index} is outside [0, {len(datasets)})"
        )
    return [datasets[index]]


def main() -> None:
    parser = _parser()
    args = parser.parse_args()
    finetune_kwargs = {
        key: value
        for key, value in (
            ("finetune_epochs", args.finetune_epochs),
            ("finetune_iters_per_epoch", args.finetune_iters_per_epoch),
            ("finetune_lr", args.finetune_lr),
            ("finetune_train_size", args.finetune_train_size),
            ("finetune_context_frac", args.finetune_context_frac),
            ("finetune_val_frac", args.finetune_val_frac),
        )
        if value is not None
    }
    if finetune_kwargs and not args.finetune:
        parser.error("--finetune-* options require --finetune")
    if args.compile and args.finetune:
        parser.error("--compile is only supported for inference for now")
    _add_source_path(args.scoringbench_path)

    config_module = importlib.import_module("scoringbench.univariate.config")
    datasets_module = importlib.import_module(
        "scoringbench.univariate.datasets"
    )
    runner_module = importlib.import_module("scoringbench.univariate.runner")
    models_module = importlib.import_module(
        "benchmark.tabular.scoringbench.models"
    )

    datasets = datasets_module.get_DATASETS_CONFIG()
    if args.dataset is not None:
        datasets = _select_datasets(datasets, name=args.dataset, index=None)
    datasets = datasets_module.validate_datasets(datasets)
    datasets = _select_datasets(
        datasets,
        name=None,
        index=args.dataset_index,
    )

    wrapper = models_module.WRAPPERS[args.model]
    model_config = models_module.MODEL_CONFIGS[args.model]
    seed = config_module.SEED if args.seed is None else args.seed
    sample_size = (
        config_module.SAMPLE_SIZE
        if args.sample_size is None
        else args.sample_size
    )
    n_repeats_cv = (
        config_module.N_REPEATS_CV
        if args.n_repeats_cv is None
        else args.n_repeats_cv
    )
    n_folds = 2 if args.lite else config_module.N_FOLDS
    factory = partial(
        wrapper,
        seed=seed,
        batch_size=args.batch_size,
        compile=args.compile,
        finetune=args.finetune,
        **finetune_kwargs,
    )
    method_name = model_config.method + ("_finetuned" if args.finetune else "")
    if args.compile:
        method_name += "_compiled"
        graphs = models_module.warmup(factory)
    if finetune_kwargs:
        # The runner caches by model_name+fold alone, so different configs
        # need different names or a rerun reuses the first run's result.
        variant = "_".join(
            f"{key}={value}" for key, value in sorted(finetune_kwargs.items())
        )
        method_name = f"{method_name}_{variant}"
    results = runner_module.run_benchmark(
        datasets_config=datasets,
        model_factories={method_name: factory},
        output_dir=args.output_dir,
        n_folds=n_folds,
        n_repeats_cv=n_repeats_cv,
        seed=seed,
        sample_size=sample_size,
    )
    if args.compile:
        if models_module.num_graphs() != graphs:
            raise SystemExit("Graphs were compiled outside of the warm-up")
        # ScoringBench records a fold that failed to compile again as an error.
        if "error" in results and results["error"].notna().any():
            raise SystemExit("ScoringBench failed on folds, see the log")
    failed = {dataset["name"] for dataset in datasets}.difference(
        results.get("dataset", ())
    )
    if failed:
        raise SystemExit(f"ScoringBench failed on {sorted(failed)}")


if __name__ == "__main__":
    main()
