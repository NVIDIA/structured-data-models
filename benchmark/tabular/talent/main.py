# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run an SDM tabular model on TALENT."""

from __future__ import annotations

import argparse
import json
import traceback
from pathlib import Path

import TALENT
import torch

from benchmark.tabular.finetune import (
    FINETUNE_CONTEXT_FRAC,
    FINETUNE_ITERS_PER_EPOCH,
    FINETUNE_LR,
    FINETUNE_TRAIN_SIZE,
    FINETUNE_VAL_FRAC,
)
from benchmark.tabular.talent.models import (
    MODEL_CONFIGS,
    UnsupportedDatasetError,
    register_sdm_method,
    warmup_compile,
)

SEED_NUM = 15
BENCHMARK_DIR = Path(__file__).parent.parent


def _write(path: Path, record: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(record, indent=2) + "\n")
    temporary.replace(path)


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--model", choices=tuple(MODEL_CONFIGS), default="tabiclv2"
)
parser.add_argument("--dataset-path", type=Path, required=True)
parser.add_argument("--dataset")
parser.add_argument(
    "--output-dir", type=Path, default=BENCHMARK_DIR / "talent_out"
)
parser.add_argument(
    "--finetune",
    action="store_true",
    help="Full fine-tune the model on each dataset's training split.",
)
parser.add_argument("--finetune-epochs", type=int)
parser.add_argument(
    "--finetune-iters-per-epoch", type=int, default=FINETUNE_ITERS_PER_EPOCH
)
parser.add_argument("--finetune-lr", type=float, default=FINETUNE_LR)
parser.add_argument(
    "--finetune-train-size", type=int, default=FINETUNE_TRAIN_SIZE
)
parser.add_argument(
    "--finetune-context-frac", type=float, default=FINETUNE_CONTEXT_FRAC
)
parser.add_argument(
    "--finetune-val-frac", type=float, default=FINETUNE_VAL_FRAC
)
parser.add_argument(
    "--attention-backend",
    choices=("torch", "fp8", "fp8_query_scale", "sage"),
    default="torch",
    help="'fp8' computes FP8 query scales per call, 'fp8_query_scale' "
    "reuses fitted FP8 query scales, and 'sage' runs SageAttention2++-style "
    "INT8 attention on datasets large enough to benefit.",
)
parser.add_argument(
    "--compile",
    action="store_true",
    help="Enable torch.compile. A warm-up step compiles the graphs first.",
)
args = parser.parse_args()
if args.attention_backend != "torch" and args.finetune:
    raise ValueError(
        f"--attention-backend {args.attention_backend} is only supported for "
        "inference for now; drop --finetune or --attention-backend "
        f"{args.attention_backend}."
    )
if args.compile and args.finetune:
    raise ValueError("--compile is only supported for inference for now.")

register_sdm_method()
root = args.dataset_path.resolve()
datasets = (
    [args.dataset]
    if args.dataset
    else sorted(
        path.name
        for path in root.iterdir()
        if path.is_dir() and (path / "info.json").is_file()
    )
)
if not datasets:
    raise FileNotFoundError(f"No TALENT datasets found under {root}")

model = MODEL_CONFIGS[args.model]
model_label = args.model + ("-finetuned" if args.finetune else "")
method = f"[SDM] {model.name}" + ("-FT" if args.finetune else "")
config = {
    "model": {},
    "training": {"n_bins": 2},
    "general": {
        "model": args.model,
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "num_estimators": model.num_estimators,
        "finetune": args.finetune,
        "finetune_epochs": args.finetune_epochs,
        "finetune_iters_per_epoch": args.finetune_iters_per_epoch,
        "finetune_lr": args.finetune_lr,
        "finetune_train_size": args.finetune_train_size,
        "finetune_context_frac": args.finetune_context_frac,
        "finetune_val_frac": args.finetune_val_frac,
        "attention_backend": args.attention_backend,
    },
}
if args.attention_backend != "torch":
    model_label += f"-{args.attention_backend}"
    method += f"-{args.attention_backend.upper()}"
if args.compile:
    config["general"]["compile"] = True
    model_label += "-compile"
    method += "-Compiled"
    with torch._dynamo.config.patch(fail_on_recompile_limit_hit=True):
        warmup_compile(config)
    # No timed fit or prediction may compile.
    torch.compiler.set_stance("fail_on_recompile")

failed = False
for dataset in datasets:
    path = args.output_dir / model_label / dataset / "result.json"
    cached = json.loads(path.read_text()) if path.is_file() else {}
    if (
        cached.get("status") in {"success", "unsupported"}
        and cached.get("config") == config
        and cached.get("seed_num") == SEED_NUM
    ):
        if (
            cached.get("method") != method
            or cached.get("model") != model_label
        ):
            cached["method"] = method
            cached["model"] = model_label
            _write(path, cached)
        print(f"{dataset}: cached")
        continue

    print(f"{dataset}: running")
    record: dict[str, object]
    try:
        result = TALENT.run_from_dataset(
            "sdm",
            dataset,
            str(root),
            config=config,
            seed_num=SEED_NUM,
            tune=False,
            tune_threshold=False,
            return_method=True,
        )
        record = {
            "status": "success",
            "dataset": dataset,
            "model": model_label,
            "method": method,
            "config": config,
            "seed_num": SEED_NUM,
            "attention_backend": result.method.attention_backend,
            "result": result.to_dict(),
        }
        # Drop the previous dataset's fitted method and data.
        del result
    except UnsupportedDatasetError as error:
        record = {
            "status": "unsupported",
            "dataset": dataset,
            "model": model_label,
            "method": method,
            "config": config,
            "seed_num": SEED_NUM,
            "error": str(error),
        }
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        failed = True
        continue
    _write(path, record)

if failed:
    raise SystemExit(1)
