# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Measure eager host launch overhead using diagnostic CUDA graphs."""

import argparse
import gc
import json
import statistics
import time
from pathlib import Path
from typing import Any

import torch

from benchmark.tabular.tabiclv2.runtime import make_data
from sdm.models import TabICLv2


def measure(fn: Any, repeats: int) -> dict[str, float]:
    wall = []
    host = []
    for _ in range(repeats):
        torch.cuda.synchronize()
        start = time.perf_counter()
        fn()
        enqueue = time.perf_counter()
        torch.cuda.synchronize()
        wall.append((time.perf_counter() - start) * 1000)
        host.append((enqueue - start) * 1000)
    return {
        "wall_ms": statistics.median(wall),
        "host_ms": statistics.median(host),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--shapes",
        nargs="+",
        default=["128x16", "512x16", "2048x64", "8192x64"],
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=15)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    model = TabICLv2(task="classification", device="cuda").models[
        "classification"
    ]
    results = []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        for shape in args.shapes:
            rows, columns = map(int, shape.split("x"))
            _, x, y = make_data(rows, columns, "numerical", 0, 2)
            y = y[:, : rows * 3 // 4]

            def fn(x: torch.Tensor = x, y: torch.Tensor = y) -> Any:
                return model(x, y, num_classes=10)

            for _ in range(5):
                fn()
            expected = fn().clone()
            eager = measure(fn, args.repeats)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                captured = fn()
            graph.replay()
            torch.cuda.synchronize()
            torch.testing.assert_close(captured, expected, rtol=0, atol=0)
            replay = measure(graph.replay, args.repeats)
            trace = args.output.with_name(f"launch-{shape}.json")
            with torch.profiler.profile(
                activities=[
                    torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA,
                ]
            ) as prof:
                with torch.profiler.record_function("raw_model"):
                    fn()
                torch.cuda.synchronize()
            prof.export_chrome_trace(str(trace))
            events = json.loads(trace.read_text())["traceEvents"]
            kernels = [e for e in events if e.get("cat") == "kernel"]
            active_us = sum(e["dur"] for e in kernels)
            span_us = max(e["ts"] + e["dur"] for e in kernels) - min(
                e["ts"] for e in kernels
            )
            result = {
                "shape": shape,
                "eager": eager,
                "graph_replay": replay,
                "graph_speedup": eager["wall_ms"] / replay["wall_ms"],
                "kernel_count": len(kernels),
                "profiled_kernel_ms": active_us / 1000,
                "profiled_kernel_span_ms": span_us / 1000,
                "profiled_gpu_active_fraction": active_us / span_us,
            }
            results.append(result)
            print(json.dumps(result), flush=True)
            args.output.write_text(json.dumps(results, indent=2) + "\n")
            del graph, captured, expected, x, y
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
