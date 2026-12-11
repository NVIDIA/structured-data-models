# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

r"""Time KumoTabular-Large fit and predict on random tables.

The table shape comes from the command line or from presets with the shapes
that TabArena and BeyondArena datasets have after AutoGluon's preprocessing.
The model runs with the settings of ``benchmark/tabular/model.py``.
"""

import argparse
import json
import os
import time
import zlib
from pathlib import Path
from typing import Any

import torch

import sdm
from benchmark.tabular.fp8 import KV_CACHE_DTYPES, use_fp8
from benchmark.tabular.synthetic.presets import (
    BEYONDARENA_PRESETS,
    TABARENA_PRESETS,
)

SUITES = {"tabarena": TABARENA_PRESETS, "beyondarena": BEYONDARENA_PRESETS}
DEFAULTS = {
    "context_rows": 8192,
    "test_rows": 1024,
    "numerical_cols": 10,
    "cardinalities": {},
    "problem_type": "binary",
    "num_classes": 2,
    "numerical_missing": 0.0,
    "categorical_missing": 0.0,
}
NUM_ESTIMATORS = 16

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--preset",
    action="append",
    help="'tabarena', 'beyondarena', or a dataset of either; repeatable.",
)
parser.add_argument("--context-rows", type=int)
parser.add_argument("--test-rows", type=int)
parser.add_argument("--numerical-cols", type=int)
parser.add_argument("--categorical-cols", type=int)
parser.add_argument(
    "--cardinality",
    type=int,
    default=10,
    help="Categories per categorical column of --categorical-cols.",
)
parser.add_argument(
    "--problem-type",
    choices=("binary", "multiclass", "regression"),
)
parser.add_argument("--num-classes", type=int)
parser.add_argument("--missing", type=float, help="Fraction of missing cells.")
parser.add_argument(
    "--attention-backend",
    choices=("torch", "fp8", "fp8_query_scale", "sage"),
    default="torch",
)
parser.add_argument(
    "--force-backend",
    action="store_true",
    help="Use the backend on every table, not only where the benchmarks do.",
)
parser.add_argument("--max-context-rows", type=int, help="Skip larger tables.")
parser.add_argument("--output", type=Path, help="Append JSON lines here.")
args = parser.parse_args()

device = torch.device("cuda")
models: dict[tuple[str, str], sdm.models.KumoTabular] = {}


def make_features(
    shape: dict[str, Any],
    rows: int,
    generator: torch.Generator,
) -> sdm.TableTensor:
    kwargs = {"generator": generator, "device": device}
    numerical = torch.randn(rows, shape["numerical_cols"], **kwargs)
    is_missing = torch.rand(numerical.shape, **kwargs)
    numerical[is_missing < shape["numerical_missing"]] = float("nan")
    blocks = [torch.empty(rows, 0, dtype=torch.long, device=device)]
    for cardinality, count in shape["cardinalities"].items():
        block = torch.randint(max(cardinality, 1), (rows, count), **kwargs)
        if cardinality == 0:  # A column that is entirely missing.
            block.fill_(-1)
        blocks.append(block)
    code = torch.cat(blocks, dim=-1).int()
    is_missing = torch.rand(code.shape, **kwargs)
    code[is_missing < shape["categorical_missing"]] = -1
    return sdm.TableTensor(
        columns={
            "numerical": [f"num_{i}" for i in range(numerical.size(-1))],
            "categorical": [f"cat_{i}" for i in range(code.size(-1))],
        },
        numerical=numerical,
        categorical=sdm.CategoricalTensor(
            code=code,
            categories=[
                torch.arange(cardinality, device=device)
                for cardinality, count in shape["cardinalities"].items()
                for _ in range(count)
            ],
        ),
    )


def make_target(
    shape: dict[str, Any],
    rows: int,
    generator: torch.Generator,
) -> sdm.TableTensor:
    if shape["problem_type"] == "regression":
        return sdm.TableTensor(
            columns={"numerical": ["target"]},
            numerical=torch.randn(rows, 1, generator=generator, device=device),
        )
    # Every class occurs at least once.
    num_classes = shape["num_classes"]
    order = torch.randperm(rows, generator=generator, device=device)
    code = order.remainder(num_classes).int()
    return sdm.TableTensor(
        columns={"categorical": ["target"]},
        categorical=sdm.CategoricalTensor(
            code=code.unsqueeze(-1),
            categories=[torch.arange(num_classes, device=device)],
        ),
    )


def gib(value: int) -> float:
    return round(value / 2**30, 3)


def run(name: str, shape: dict[str, Any], backend: str) -> dict[str, Any]:
    task = "regression"
    if shape["problem_type"] != "regression":
        task = "classification"
    if (task, backend) not in models:
        models[task, backend] = sdm.models.KumoTabular(
            task=task,
            attention_backend={"icl": backend},
            device=device,
        )
        # Load the network and compile kernels outside the timed calls.
        warmup = {**shape, "context_rows": 8192, "test_rows": 100}
        run(name=name, shape=warmup, backend=backend)
    model = models[task, backend]
    generator = torch.Generator(device).manual_seed(zlib.crc32(name.encode()))
    x = make_features(shape, shape["context_rows"], generator)
    y = make_target(shape, shape["context_rows"], generator)
    x_test = make_features(shape, shape["test_rows"], generator)

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    rows, columns = x.shape[-2:]
    small = rows <= 2_000 and rows * columns < 50_000
    with torch.autocast("cuda", torch.float16):
        model.fit(
            x=x,
            y=y,
            recipe=model.default_recipe(),
            num_estimators=NUM_ESTIMATORS,
            estimator_batch_size=NUM_ESTIMATORS if small else 1,
            generator=torch.Generator(device).manual_seed(0),
            kv_cache_dtype=KV_CACHE_DTYPES.get(backend),
        )
    torch.cuda.synchronize()
    result = {
        "fit_s": round(time.perf_counter() - start, 4),
        "fit_peak_allocated_gib": gib(torch.cuda.max_memory_allocated()),
        "fit_peak_reserved_gib": gib(torch.cuda.max_memory_reserved()),
    }

    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    with torch.inference_mode(), torch.autocast("cuda", torch.float16):
        model.predict(x_test)
    torch.cuda.synchronize()
    return result | {
        "predict_s": round(time.perf_counter() - start, 4),
        "predict_peak_allocated_gib": gib(torch.cuda.max_memory_allocated()),
        "predict_peak_reserved_gib": gib(torch.cuda.max_memory_reserved()),
    }


presets: dict[str, dict[str, Any]] = {}
for name in args.preset or []:
    matches = SUITES.get(name) or {
        key: shape
        for key, shape in (TABARENA_PRESETS | BEYONDARENA_PRESETS).items()
        if key == name or key.startswith(f"{name}/")
    }
    if not matches:
        raise ValueError(f"Unknown preset {name!r}")
    presets |= matches
overrides: dict[str, Any] = {
    key: value
    for key in (
        "context_rows",
        "test_rows",
        "numerical_cols",
        "problem_type",
        "num_classes",
    )
    if (value := getattr(args, key)) is not None
}
if args.categorical_cols is not None:
    overrides["cardinalities"] = {args.cardinality: args.categorical_cols}
if args.missing is not None:
    overrides["numerical_missing"] = overrides["categorical_missing"] = (
        args.missing
    )

results = []
for name, preset in (presets or {"custom": {}}).items():
    shape = DEFAULTS | preset | overrides
    if (
        args.max_context_rows is not None
        and shape["context_rows"] > args.max_context_rows
    ):
        continue
    # As in benchmark/tabular/tabarena/main.py.
    checks = "0" if name in TABARENA_PRESETS else "1"
    os.environ["SDM_ENABLE_CATEGORY_CHECKS"] = checks
    columns = shape["numerical_cols"] + sum(shape["cardinalities"].values())
    backend = args.attention_backend
    if not args.force_backend and not use_fp8(shape["context_rows"], columns):
        backend = "torch"
    result = {
        "preset": name,
        "context_rows": shape["context_rows"],
        "test_rows": shape["test_rows"],
        "columns": columns,
        "problem_type": shape["problem_type"],
        "backend": args.attention_backend,
        "backend_used": backend,
    }
    try:
        result |= run(name=name, shape=shape, backend=backend)
    except torch.OutOfMemoryError as error:
        result["error"] = str(error)[:200]
        torch.cuda.empty_cache()
    print(json.dumps(result), flush=True)
    results.append(result)
    if args.output is not None:
        with open(args.output, "a") as f:
            f.write(json.dumps(result) + "\n")

fit_s = sum(result.get("fit_s", 0) for result in results)
predict_s = sum(result.get("predict_s", 0) for result in results)
print(f"{len(results)} tables: fit {fit_s:.0f}s, predict {predict_s:.0f}s")
