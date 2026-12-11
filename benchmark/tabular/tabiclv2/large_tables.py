# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Measure large-table raw inference without preprocessing or profiling."""

import argparse
import gc
import json
import platform
import subprocess
from pathlib import Path
from typing import Any
from unittest.mock import patch

import torch
from torch import Tensor

from benchmark.tabular.tabiclv2.runtime import make_data, measure
from sdm.models import TabICLv2


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rows", type=int, nargs="+", default=[50_000, 100_000]
    )
    parser.add_argument("--columns", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.predictions.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    model = TabICLv2(task="classification", device="cuda").models[
        "classification"
    ]
    report: dict[str, Any] = {
        "environment": {
            "torch": torch.__version__,
            "python": platform.python_version(),
            "gpu": torch.cuda.get_device_name(),
            "revision": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True
            ).strip(),
            "sdm_diff": subprocess.check_output(
                ["git", "diff", "--", "sdm"], text=True
            ),
            "precision": "FP32 weights, FP16 CUDA autocast",
            "scope": "raw model, numerical features, one table/estimator",
            "warmups": 2,
            "repeats": args.repeats,
        },
        "cases": [],
    }
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        for rows in args.rows:
            print(f"Starting {rows} x {args.columns}", flush=True)
            table, x, y = make_data(rows, args.columns, "numerical", 0, 2)
            del table
            train = rows * 3 // 4
            y = y[:, :train]

            def run(x: Tensor = x, y: Tensor = y) -> Tensor:
                return model(x, y, num_classes=10)

            case: dict[str, Any] = {
                "rows": rows,
                "columns": args.columns,
                "context_rows": train,
                "query_rows": rows - train,
                "raw": measure(run, args.repeats),
            }
            events: dict[str, list[torch.cuda.Event]] = {}
            for name in ("row_embedding", "icl_block"):
                module = getattr(model, name)
                original = module.forward

                def wrapped(
                    *inputs: Any,
                    original: Any = original,
                    name: str = name,
                    events: dict[str, list[torch.cuda.Event]] = events,
                    **kwargs: Any,
                ) -> Any:
                    start = torch.cuda.Event(enable_timing=True)
                    end = torch.cuda.Event(enable_timing=True)
                    start.record()
                    result = original(*inputs, **kwargs)
                    end.record()
                    events[name] = [start, end]
                    return result

                with patch.object(module, "forward", wrapped):
                    result = run()
                torch.cuda.synchronize()
                del result
            case["diagnostic_stage_ms"] = {
                name: start.elapsed_time(end)
                for name, (start, end) in events.items()
            }
            result = run()[..., :2].float().softmax(-1)
            case["finite"] = bool(result.isfinite().all())
            torch.save(result.cpu(), args.predictions / f"{rows}.pt")
            report["cases"].append(case)
            args.output.write_text(json.dumps(report, indent=2) + "\n")
            print(json.dumps(case), flush=True)
            del result, x, y, run
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
