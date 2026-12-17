# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import argparse
import json
import statistics
import time
from pathlib import Path

import torch

import sdm

parser = argparse.ArgumentParser()
parser.add_argument("--model", default="KumoTabular")
parser.add_argument("--context-rows", type=int, default=8192)
parser.add_argument("--test-rows", type=int, default=1024)
parser.add_argument("--numerical-cols", type=int, default=10)
parser.add_argument("--categorical-cols", type=int, default=0)
parser.add_argument("--cardinality", type=int, default=10)
parser.add_argument("--problem-type", choices=("binary", "multiclass", "regression"), default="binary")  # noqa: E501  # fmt: skip
parser.add_argument("--num-classes", type=int, default=2)
parser.add_argument("--num-estimators", type=int, default=16)
parser.add_argument("--estimator-batch-size", type=int, default=1)
parser.add_argument(
    "--offload",
    choices=("cpu",),
    help="Offload activations to pinned CPU memory during fit "
    "(requires --estimator-batch-size 1).",
)
parser.add_argument("--warmup", type=int, default=1)
parser.add_argument("--measurements", type=int, default=5)
parser.add_argument("--missing", type=float, default=0.0)
parser.add_argument("--attention-backend", choices=("torch", "fp8", "fp8_query_scale", "sage"), default="torch")  # noqa: E501  # fmt: skip
parser.add_argument("--output", type=Path)
args = parser.parse_args()

device = torch.device("cuda")


def make_features(
    rows: int,
    generator: torch.Generator,
) -> sdm.TableTensor:
    numerical = torch.randn(
        rows, args.numerical_cols, generator=generator, device=device
    )
    is_missing = torch.rand(
        numerical.shape, generator=generator, device=device
    )
    numerical[is_missing < args.missing] = float("nan")
    cardinality = args.cardinality
    code = torch.randint(
        max(cardinality, 1),
        (rows, args.categorical_cols),
        generator=generator,
        device=device,
    ).int()
    if cardinality == 0:
        code.fill_(-1)
    is_missing = torch.rand(code.shape, generator=generator, device=device)
    code[is_missing < args.missing] = -1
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
                for _ in range(args.categorical_cols)
            ],
        ),
    )


def make_target(
    rows: int,
    generator: torch.Generator,
) -> sdm.TableTensor:
    if args.problem_type == "regression":
        return sdm.TableTensor(
            columns={"numerical": ["target"]},
            numerical=torch.randn(rows, 1, generator=generator, device=device),
        )
    # Every class occurs at least once.
    num_classes = args.num_classes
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


def run(
    model: sdm.models.ICLModel,
    x: sdm.TableTensor,
    y: sdm.TableTensor,
    x_test: sdm.TableTensor,
) -> dict[str, float]:
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    with torch.autocast("cuda", torch.float16):
        model.fit(
            x=x,
            y=y,
            recipe=model.default_recipe(),
            num_estimators=args.num_estimators,
            estimator_batch_size=args.estimator_batch_size,
            offload=args.offload,
            generator=torch.Generator(device).manual_seed(0),
        )
    torch.cuda.synchronize()
    result = {
        "fit_s": time.perf_counter() - start,
        "fit_peak_allocated_gib": gib(torch.cuda.max_memory_allocated()),
        "fit_peak_reserved_gib": gib(torch.cuda.max_memory_reserved()),
    }

    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    with torch.inference_mode(), torch.autocast("cuda", torch.float16):
        model.predict(x_test)
    torch.cuda.synchronize()
    return result | {
        "predict_s": time.perf_counter() - start,
        "predict_peak_allocated_gib": gib(torch.cuda.max_memory_allocated()),
        "predict_peak_reserved_gib": gib(torch.cuda.max_memory_reserved()),
    }


generator = torch.Generator(device).manual_seed(0)
x = make_features(args.context_rows, generator)
y = make_target(args.context_rows, generator)
x_test = make_features(args.test_rows, generator)
task = "regression" if args.problem_type == "regression" else "classification"
model = getattr(sdm.models, args.model)(
    task=task,
    pretrained=False,
    attention_backend={"icl": args.attention_backend},
    device=device,
)
for _ in range(args.warmup):
    run(model, x, y, x_test)
measurements = [run(model, x, y, x_test) for _ in range(args.measurements)]
result = {
    **{key: value for key, value in vars(args).items() if key != "output"},
    "fit_s": round(statistics.mean(m["fit_s"] for m in measurements), 4),
    "predict_s": round(
        statistics.mean(m["predict_s"] for m in measurements), 4
    ),
    **{
        key: max(m[key] for m in measurements)
        for key in (
            "fit_peak_allocated_gib",
            "fit_peak_reserved_gib",
            "predict_peak_allocated_gib",
            "predict_peak_reserved_gib",
        )
    },
}
print(json.dumps(result), flush=True)
if args.output is not None:
    with open(args.output, "a") as f:
        f.write(json.dumps(result) + "\n")
