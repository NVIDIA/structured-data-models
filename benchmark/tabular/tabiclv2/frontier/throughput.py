# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Measure FP16/FP32-accumulator GEMM and long-attention throughput."""

import argparse
import functools
import json
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from benchmark.tabular.tabiclv2.runtime import measure


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--rows", type=int, nargs="*", default=[8192, 50000, 100000]
    )
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--skip-matmul", action="store_true")
    parser.add_argument("--trace-dir", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_fp16_accumulation = False
    report: dict[str, Any] = {
        "environment": {
            "torch": torch.__version__,
            "torch_revision": torch.version.git_version,
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(),
            "precision": "FP16 inputs/output; FP32 accumulation",
        },
        "cases": [],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        if not args.skip_matmul:
            for m, n, k in (
                (4096, 4096, 4096),
                (8192, 8192, 8192),
                (16384, 1024, 512),
            ):
                x = torch.randn(m, k, device="cuda", dtype=torch.float16)
                w = torch.randn(k, n, device="cuda", dtype=torch.float16)
                stats = measure(
                    functools.partial(torch.mm, x, w), args.repeats
                )
                row = {
                    "operation": "matmul",
                    "shape": [m, n, k],
                    "stats": stats,
                    "tflops": 2 * m * n * k / stats["median_ms"] / 1e9,
                }
                report["cases"].append(row)
                print(json.dumps(row), flush=True)
        for rows in args.rows:
            keys = rows * 3 // 4
            q = torch.randn(1, rows, 8, 64, device="cuda", dtype=torch.float16)
            k = torch.randn(1, keys, 8, 64, device="cuda", dtype=torch.float16)
            v = torch.randn_like(k)
            fn = functools.partial(
                F.scaled_dot_product_attention,
                q.transpose(1, 2),
                k.transpose(1, 2),
                v.transpose(1, 2),
            )
            with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                stats = measure(fn, args.repeats)
                row: dict[str, Any] = {
                    "operation": "flash_attention",
                    "shape": [1, rows, keys, 8, 64],
                    "stats": stats,
                    "tflops": 4
                    * rows
                    * keys
                    * 8
                    * 64
                    / stats["median_ms"]
                    / 1e9,
                }
                if args.trace_dir is not None:
                    args.trace_dir.mkdir(parents=True, exist_ok=True)
                    trace = args.trace_dir / f"attention-{rows}.json"
                    with torch.profiler.profile(
                        activities=[torch.profiler.ProfilerActivity.CUDA]
                    ) as profile:
                        fn()
                        torch.cuda.synchronize()
                    profile.export_chrome_trace(str(trace))
                    row["launches"] = [
                        {
                            "name": event["name"],
                            "duration_us": event["dur"],
                            "resources": {
                                key: event["args"][key]
                                for key in (
                                    "registers per thread",
                                    "shared memory",
                                    "grid",
                                    "block",
                                )
                                if key in event["args"]
                            },
                        }
                        for event in json.loads(trace.read_text())[
                            "traceEvents"
                        ]
                        if event.get("cat") == "kernel"
                    ]
                report["cases"].append(row)
                print(json.dumps(row), flush=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
