# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Measure individual eager optimizations and their pretrained output drift."""

import argparse
import contextlib
import functools
import json
import types
from pathlib import Path
from typing import Any
from unittest.mock import patch

import torch

from benchmark.tabular.tabiclv2.experiments import adaptive_embedding
from benchmark.tabular.tabiclv2.kernels import install
from benchmark.tabular.tabiclv2.runtime import make_data, measure
from sdm.models import TabICLv2

VARIANTS = {
    "residual": ["norm", "rope", "qass", "dispatch", "residual"],
    "ffn": ["norm", "rope", "qass", "dispatch", "ffn"],
    "fused": ["norm", "rope", "qass", "dispatch", "residual", "ffn"],
    "adaptive-fused": ["norm", "rope", "qass", "dispatch", "residual", "ffn"],
    "baseline": [],
    "norm": ["norm"],
    "rope": ["rope"],
    "qass": ["qass"],
    "kernels": ["norm", "rope", "qass"],
    "direct": ["dispatch"],
    "kernels-direct": ["norm", "rope", "qass", "dispatch"],
    "kernels-packed": ["norm", "rope", "qass", "dispatch", "packed"],
    "adaptive-direct": ["norm", "rope", "qass", "dispatch"],
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--shapes",
        nargs="+",
        default=["128x16", "512x16", "2048x64", "8192x64", "2048x256"],
    )
    parser.add_argument(
        "--variants", nargs="+", choices=list(VARIANTS), default=list(VARIANTS)
    )
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument(
        "--task",
        choices=["classification", "regression"],
        default="classification",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    core = TabICLv2(task=args.task, device="cuda").models[args.task]
    results = []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        for shape in args.shapes:
            rows, columns = map(int, shape.split("x"))
            _, x, y = make_data(rows, columns, "numerical", 0, 3)
            y = (
                y[:, : rows * 3 // 4]
                if args.task == "classification"
                else x[:, : rows * 3 // 4, 0]
            )
            fn = functools.partial(
                core,
                x,
                y,
                num_classes=10 if args.task == "classification" else None,
            )
            expected = fn().clone().float()
            for name in args.variants:
                originals = [
                    (module, module.forward) for module in core.modules()
                ]
                try:
                    with contextlib.ExitStack() as stack:
                        if VARIANTS[name]:
                            install(core, VARIANTS[name])
                        if name.startswith("adaptive"):
                            embedding = core.row_embedding
                            stack.enter_context(
                                patch.object(
                                    embedding,
                                    "forward",
                                    functools.partial(
                                        types.MethodType(
                                            adaptive_embedding, embedding
                                        ),
                                        original=embedding.forward,
                                    ),
                                )
                            )
                        torch.clear_autocast_cache()
                        actual = fn().clone().float()
                        difference: dict[str, Any] = {
                            "logit_max_abs": (actual - expected)
                            .abs()
                            .max()
                            .item()
                        }
                        if args.task == "classification":
                            actual = (actual[..., :3] / 0.9).softmax(-1)
                            target = (expected[..., :3] / 0.9).softmax(-1)
                            difference.update(
                                probability_max_abs=(actual - target)
                                .abs()
                                .max()
                                .item(),
                                probability_rms=(actual - target)
                                .square()
                                .mean()
                                .sqrt()
                                .item(),
                                prediction_agreement=(
                                    actual.argmax(-1) == target.argmax(-1)
                                )
                                .float()
                                .mean()
                                .item(),
                            )
                        result = {
                            "shape": shape,
                            "variant": name,
                            "task": args.task,
                            **measure(fn, args.repeats),
                            **difference,
                        }
                        results.append(result)
                        args.output.write_text(
                            json.dumps(results, indent=2) + "\n"
                        )
                        print(json.dumps(result), flush=True)
                finally:
                    for module, original in originals:
                        module.forward = original
                    torch.clear_autocast_cache()


if __name__ == "__main__":
    main()
