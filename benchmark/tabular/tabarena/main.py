# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

r"""Run an SDM tabular model on TabArena."""

import argparse
import gc
import os
from pathlib import Path

import torch
from tabarena.benchmark.experiment import TabArenaV0pt1ExperimentBundle
from tabarena.contexts import TabArenaContext
from tabarena.utils.config_utils import ConfigGenerator

from benchmark.tabular.model import (
    MODEL_CONFIGS,
    add_finetune_args,
    finetune_config_overrides,
)

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--model",
    choices=tuple(MODEL_CONFIGS),
    default="tabiclv2",
    help="SDM model to benchmark.",
)
parser.add_argument(
    "--dataset",
    help="Run only the selected TabArena dataset.",
)
parser.add_argument(
    "--subset",
    action="append",
    help="Filter tasks; repeat to combine filters.",
)
parser.add_argument(
    "--max_context_size",
    type=int,
    help="Subsample the context to at most this many rows.",
)
parser.add_argument(
    "--max_columns",
    type=int,
    help="Select at most this many columns per estimator.",
)
parser.add_argument(
    "--batch_size",
    type=int,
    help="Prediction batch size.",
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
add_finetune_args(parser)
args = parser.parse_args()

os.environ["SDM_ENABLE_CATEGORY_CHECKS"] = "0"

model_config = MODEL_CONFIGS[args.model]
backend_suffix = (
    "" if args.attention_backend == "torch" else f"-{args.attention_backend}"
)
result_dir = (
    Path(__file__).parent.parent
    / "tabarena_out"
    / (
        model_config.name
        + backend_suffix
        + ("-compile" if args.compile else "-eager")
    )
    / "outer_model"
)

config = {
    "max_context_size": args.max_context_size,
    "max_columns": args.max_columns,
}
if args.batch_size is not None:
    config["ag.max_batch_size"] = args.batch_size
finetune_overrides = finetune_config_overrides(args)
is_finetuning = args.model.endswith("-ft")
if finetune_overrides and not is_finetuning:
    raise ValueError(
        f"--finetune_* flags were passed but --model {args.model!r} isn't "
        "a '-ft' variant, so fine-tuning is disabled and the flags would "
        "silently have no effect; pass the matching '-ft' model instead."
    )
if args.attention_backend != "torch" and is_finetuning:
    raise ValueError(
        f"--attention-backend {args.attention_backend} is only supported for "
        "inference for now; pass a model without '-ft' or drop "
        f"--attention-backend {args.attention_backend}."
    )
if args.compile and is_finetuning:
    raise ValueError("--compile is only supported for inference for now.")
config.update(finetune_overrides)

if finetune_overrides:
    # tabarena's cache key is positional, not content-based; key by
    # hyperparameters so different LRs don't silently collide.
    variant = "_".join(
        f"{key}={value}" for key, value in sorted(config.items())
    )
    result_dir = result_dir / variant
result_dir.mkdir(parents=True, exist_ok=True)
config["attention_backend"] = args.attention_backend
if args.compile:
    config["compile"] = True

generator = ConfigGenerator(
    search_space={},
    model_cls=model_config.model_cls,
    manual_configs=[config],
)
experiments = TabArenaV0pt1ExperimentBundle(
    models=[(generator, 0)],
    outer_experiments=True,
).build_experiments()
context = TabArenaContext()
jobs = context.build_jobs(
    experiments=experiments,
    subset=args.subset,
    dataset_names=[args.dataset] if args.dataset is not None else None,
)
if args.compile:
    # No timed fit or prediction may compile.
    torch.compiler.set_stance("fail_on_recompile")
for job in jobs:
    try:
        context.run_jobs(jobs=[job], expname=result_dir, register=False)
    finally:
        gc.collect()
        if torch.cuda.is_initialized():
            torch.cuda.synchronize()
            torch._C._host_emptyCache()
            torch.cuda.empty_cache()
