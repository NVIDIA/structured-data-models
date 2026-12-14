# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Eager FP16 TabICLv2 latency, allocation peaks, and stage attribution.

Run with ``python -m benchmark.tabular.tabiclv2.runtime --help``.
Upstream is optional; add its pinned checkout's ``src`` to PYTHONPATH.
"""

from __future__ import annotations

import argparse
import contextlib
import functools
import gc
import inspect
import json
import platform
import statistics
import subprocess
import time
import types
from collections import defaultdict
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any
from unittest.mock import patch

import torch
from huggingface_hub import hf_hub_download
from torch import Tensor

from benchmark.tabular.tabiclv2.experiments import (
    adaptive_embedding,
    reuse_self_attention,
    stack_embedding,
)
from sdm import TableTensor
from sdm.models import TabICLv2
from sdm.processing import EnsembleProcessor, Processor
from sdm.processing.execution import RecipeExecution


def measure(fn: Callable[[], Any], repeats: int) -> dict[str, Any]:
    for _ in range(2):
        fn()
    torch.cuda.synchronize()
    gc.collect()
    torch.cuda.empty_cache()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    times = []
    for _ in range(repeats):
        torch.cuda.synchronize()
        start = time.perf_counter()
        result = fn()
        torch.cuda.synchronize()
        times.append(1000 * (time.perf_counter() - start))
        del result
    return {
        "median_ms": statistics.median(times),
        "min_ms": min(times),
        "samples_ms": times,
        "base_allocated_mib": base / 2**20,
        "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
        "incremental_peak_mib": (torch.cuda.max_memory_allocated() - base)
        / 2**20,
        "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
    }


class Stages:
    def __init__(self) -> None:
        self.events: dict[str, list[Any]] = defaultdict(list)
        self.cpu: dict[str, list[float]] = defaultdict(list)

    def wrap(self, name: str, fn: Callable[..., Any]) -> Callable[..., Any]:
        @functools.wraps(fn)
        def call(*args: Any, **kwargs: Any) -> Any:
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            begin = time.perf_counter()
            with torch.profiler.record_function(name):
                result = fn(*args, **kwargs)
            self.cpu[name].append(1000 * (time.perf_counter() - begin))
            end.record()
            self.events[name].append((start, end))
            return result

        return call

    def result(self) -> dict[str, Any]:
        torch.cuda.synchronize()
        return {
            key: {
                "stream_ms": sum(a.elapsed_time(b) for a, b in events),
                "host_ms": sum(self.cpu[key]),
                "calls": len(events),
            }
            for key, events in self.events.items()
        }


@contextlib.contextmanager
def instrument(model: TabICLv2, stages: Stages) -> Iterator[None]:
    with contextlib.ExitStack() as stack:
        for name in ("fit_transform", "transform", "transform_output"):
            stack.enter_context(
                patch.object(
                    RecipeExecution,
                    name,
                    stages.wrap(
                        f"recipe.{name}", getattr(RecipeExecution, name)
                    ),
                )
            )
        for name, module in model.named_modules():
            if name.endswith(
                (
                    "row_embedding",
                    "icl_block",
                    "inducing_block",
                    "output_block",
                )
            ) or (
                name.split(".")[-2:-1]
                in (["col_layers"], ["row_layers"], ["layers"])
                and name.rsplit(".", 1)[-1].isdigit()
            ):
                stack.enter_context(
                    patch.object(
                        module,
                        "forward",
                        stages.wrap(name, module.forward),
                    )
                )
        yield


@contextlib.contextmanager
def instrument_processors(stages: Stages) -> Iterator[None]:
    # Include recipes constructed during forward by patching their dispatch.
    with contextlib.ExitStack() as stack:
        for owner, method in (
            (owner, method)
            for owner, methods in (
                (Processor, ("fit", "transform", "fit_transform")),
                (
                    EnsembleProcessor,
                    (
                        "fit_ensemble",
                        "transform_ensemble",
                        "fit_transform_ensemble",
                    ),
                ),
            )
            for method in methods
        ):
            original = getattr(owner, method)

            def dispatch(
                self: Processor,
                *args: Any,
                original: Callable[..., Any] = original,
                method: str = method,
                **kwargs: Any,
            ) -> Any:
                return stages.wrap(
                    type(self).__name__ + "." + method, original
                )(self, *args, **kwargs)

            stack.enter_context(patch.object(owner, method, dispatch))
        yield


def make_data(
    rows: int,
    columns: int,
    kind: str,
    categories: int,
    classes: int,
) -> tuple[TableTensor, Tensor, Tensor]:
    generator = torch.Generator(device="cuda").manual_seed(2026)
    values = torch.randn(rows, columns, device="cuda", generator=generator)
    categorical = (
        columns
        if kind == "categorical"
        else (columns // 2 if kind == "mixed" else 0)
    )
    data = {}
    stypes = {}
    for i in range(columns):
        if i < categorical:
            codes = torch.randint(
                categories,
                (rows,),
                device="cuda",
                generator=generator,
            )
            values[:, i] = codes
            data[str(i)] = codes.cpu().numpy()
            stypes[str(i)] = "categorical"
        else:
            data[str(i)] = values[:, i].cpu().numpy()
            stypes[str(i)] = "numerical"
    table = TableTensor.from_columns(data, stypes=stypes, device="cuda")
    labels = torch.arange(rows, device="cuda") % classes
    return table, values.unsqueeze(0), labels.unsqueeze(0)


def upstream_model(task: str = "classification") -> tuple[Any, Any]:
    from tabicl._model.inference_config import InferenceConfig  # noqa: PLC0415
    from tabicl._model.tabicl import TabICL  # noqa: PLC0415

    name = "classifier" if task == "classification" else "regressor"
    ckpt = torch.load(
        hf_hub_download("jingang/TabICL", f"tabicl-{name}-v2-20260212.ckpt"),
        weights_only=True,
    )
    model = TabICL(**ckpt["config"]).eval().cuda()
    model.load_state_dict(ckpt["state_dict"])
    config = InferenceConfig()
    for group in (config.COL_CONFIG, config.ROW_CONFIG, config.ICL_CONFIG):
        group.update(
            {
                "device": torch.device("cuda:0"),
                "use_amp": True,
                "use_fa3": False,
                "offload": False,
            }
        )
    return model, config


def measure_upstream_public(
    model: Any,
    x: Tensor,
    y: Tensor,
    train: int,
    kind: str,
    repeats: int,
    task: str,
) -> dict[str, Any]:
    import pandas as pd  # noqa: PLC0415
    from tabicl import TabICLClassifier, TabICLRegressor  # noqa: PLC0415

    frame = pd.DataFrame(x[0].cpu().numpy())
    categorical = (
        x.size(-1)
        if kind == "categorical"
        else (x.size(-1) // 2 if kind == "mixed" else 0)
    )
    for i in range(categorical):
        frame[i] = pd.Categorical(frame[i].astype(int).astype(str))
    labels = y[0, :train].cpu().numpy()
    estimator_type = (
        TabICLClassifier if task == "classification" else TabICLRegressor
    )
    estimator = estimator_type(
        n_estimators=1,
        norm_methods=["none"],
        device="cuda:0",
        use_amp=True,
        use_fa3=False,
        offload_mode=False,
        kv_cache=False,
        n_jobs=torch.get_num_threads(),
    )
    estimator.model_ = model

    # Both implementations use resident weights; checkpoint I/O is excluded.
    def run() -> Any:
        with patch.object(estimator, "_load_model"):
            estimator.fit(frame.iloc[:train], labels)
        if task == "classification":
            return estimator.predict_proba(frame.iloc[train:])
        return estimator.predict(frame.iloc[train:])

    return measure(run, repeats)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shapes", nargs="+", default=None)
    parser.add_argument("--rows", type=int, nargs="+", default=[512, 2048])
    parser.add_argument("--columns", type=int, nargs="+", default=[16, 64])
    parser.add_argument(
        "--kinds", nargs="+", default=["numerical", "categorical", "mixed"]
    )
    parser.add_argument("--categories", type=int, nargs="+", default=[16, 256])
    parser.add_argument("--classes", type=int, default=2)
    parser.add_argument(
        "--task",
        choices=["classification", "regression"],
        default="classification",
    )
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--upstream", action="store_true")
    parser.add_argument(
        "--kernels",
        nargs="*",
        choices=[
            "norm",
            "rope",
            "qass",
            "dispatch",
            "packed",
            "residual",
            "ffn",
        ],
        default=[],
    )
    parser.add_argument("--upstream-public", action="store_true")
    parser.add_argument("--processors", action="store_true")
    parser.add_argument(
        "--variant",
        choices=["baseline", "shared", "stack", "adaptive"],
        default="baseline",
    )
    parser.add_argument("--column-chunk", type=int, default=16)
    parser.add_argument("--row-chunk", type=int, default=256)
    parser.add_argument("--profile", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    model = TabICLv2(task=args.task, device="cuda")
    if args.kernels:
        from benchmark.tabular.tabiclv2.kernels import install  # noqa: PLC0415

        install(model, args.kernels)
    embedding = model.models[args.task].row_embedding
    original_embedding = embedding.forward
    if args.variant == "shared":
        for layer in embedding.row_layers:
            reuse_self_attention(layer)
    elif args.variant == "adaptive":
        embedding.forward = functools.partial(
            types.MethodType(adaptive_embedding, embedding),
            original=original_embedding,
        )
    elif args.variant == "stack":
        embedding.forward = functools.partial(
            types.MethodType(stack_embedding, embedding),
            column_chunk=args.column_chunk,
            row_chunk=args.row_chunk,
        )
    upstream, config = (
        upstream_model(args.task)
        if (args.upstream or args.upstream_public)
        else (None, None)
    )
    report = {
        "environment": {
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(),
            "python": platform.python_version(),
            "sdm_revision": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True
            ).strip(),
            "args": {
                k: str(v) if isinstance(v, Path) else v
                for k, v in vars(args).items()
            },
            "precision": "FP32 weights and preprocessing; FP16 CUDA autocast",
            "sdm_diff": subprocess.check_output(
                ["git", "diff", "--", "sdm"], text=True
            ),
            "sdm_untracked": {
                path: Path(path).read_text()
                for path in subprocess.check_output(
                    [
                        "git",
                        "ls-files",
                        "--others",
                        "--exclude-standard",
                        "--",
                        "sdm",
                    ],
                    text=True,
                ).splitlines()
                if Path(path).suffix == ".py"
            },
        },
        "cases": [],
    }
    if upstream is not None:
        report["environment"]["upstream_revision"] = subprocess.check_output(
            [
                "git",
                "-C",
                str(Path(inspect.getfile(type(upstream))).parents[3]),
                "rev-parse",
                "HEAD",
            ],
            text=True,
        ).strip()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        shapes = (
            [tuple(map(int, shape.split("x"))) for shape in args.shapes]
            if args.shapes
            else [(r, c) for r in args.rows for c in args.columns]
        )
        for rows, columns in shapes:
            for kind in args.kinds:
                for categories in (
                    args.categories if kind != "numerical" else [0]
                ):
                    table, x, y = make_data(
                        rows, columns, kind, categories, args.classes
                    )
                    train = rows * 3 // 4
                    if args.task == "regression":
                        y = x[..., 0] + 0.1 * x[..., -1]
                    target = TableTensor.from_columns(
                        {"y": y[0, :train].cpu().numpy()},
                        stypes={
                            "y": "categorical"
                            if args.task == "classification"
                            else "numerical"
                        },
                        device="cuda",
                    )

                    def public(
                        table: TableTensor = table,
                        target: TableTensor = target,
                        train: int = train,
                    ) -> Any:
                        return model(
                            table[:train],
                            target,
                            table[train:],
                            num_estimators=1,
                            generator=torch.Generator(
                                device="cuda"
                            ).manual_seed(0),
                        )

                    def raw(
                        x: Tensor = x,
                        y: Tensor = y,
                        train: int = train,
                    ) -> Tensor:
                        return model.models[args.task](
                            x,
                            y[:, :train],
                            num_classes=max(10, args.classes)
                            if args.task == "classification"
                            else None,
                        )

                    case: dict[str, Any] = {
                        "rows": rows,
                        "context_rows": train,
                        "columns": columns,
                        "kind": kind,
                        "categories": categories,
                        "classes": args.classes,
                        "task": args.task,
                        "sdm_public": measure(public, args.repeats),
                        "sdm_raw": measure(raw, args.repeats),
                    }
                    if args.variant in ("stack", "adaptive"):
                        actual_variant = raw().float()
                        with patch.object(
                            embedding, "forward", original_embedding
                        ):
                            baseline_logits = raw().float()
                        if args.task == "classification":
                            actual_variant = actual_variant[
                                ..., : args.classes
                            ]
                            baseline_logits = baseline_logits[
                                ..., : args.classes
                            ]
                        case["variant_logit_max_abs_error"] = (
                            (actual_variant - baseline_logits)
                            .abs()
                            .max()
                            .item()
                        )
                        if args.task == "classification":
                            case["variant_probability_max_abs_error"] = (
                                (
                                    actual_variant.softmax(-1)
                                    - baseline_logits.softmax(-1)
                                )
                                .abs()
                                .max()
                                .item()
                            )
                    stages = Stages()
                    with instrument(model, stages):
                        public()
                    case["sdm_stages"] = stages.result()
                    if args.processors:
                        processors = Stages()
                        with instrument_processors(processors):
                            public()
                        case["sdm_processors"] = processors.result()
                    if upstream is not None:

                        def reference(
                            x: Tensor = x,
                            y: Tensor = y,
                            train: int = train,
                        ) -> Tensor:
                            return upstream(
                                x, y[:, :train], inference_config=config
                            )

                        case["upstream_raw"] = measure(reference, args.repeats)
                        actual = raw().float()
                        expected = reference().float()
                        if args.task == "classification":
                            actual = actual[..., : args.classes].softmax(-1)
                            expected = expected[..., : args.classes].softmax(
                                -1
                            )
                        case["raw_max_abs_error"] = (
                            (actual - expected).abs().max().item()
                        )
                        case["raw_comparison"] = (
                            "probabilities"
                            if args.task == "classification"
                            else "quantiles"
                        )
                        if args.task == "classification":
                            case["raw_prediction_agreement"] = (
                                (actual.argmax(-1) == expected.argmax(-1))
                                .float()
                                .mean()
                                .item()
                            )
                    if args.upstream_public:
                        case["upstream_public"] = measure_upstream_public(
                            upstream,
                            x,
                            y,
                            train,
                            kind,
                            args.repeats,
                            args.task,
                        )
                    report["cases"].append(case)
                    args.output.parent.mkdir(parents=True, exist_ok=True)
                    args.output.write_text(json.dumps(report, indent=2) + "\n")
                    print(
                        json.dumps(
                            {
                                k: v
                                for k, v in case.items()
                                if k != "sdm_stages"
                            }
                        ),
                        flush=True,
                    )
        if args.profile:
            with (
                instrument(model, Stages()),
                torch.profiler.profile(
                    activities=[
                        torch.profiler.ProfilerActivity.CPU,
                        torch.profiler.ProfilerActivity.CUDA,
                    ],
                    record_shapes=True,
                ) as prof,
            ):
                public()
            prof.export_chrome_trace(str(args.profile))
            print(
                prof.key_averages().table(
                    sort_by="self_cuda_time_total", row_limit=25
                )
            )


if __name__ == "__main__":
    main()
