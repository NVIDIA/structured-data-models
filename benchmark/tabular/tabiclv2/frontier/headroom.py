# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare steady eager latency with separately profiled CUDA activity."""

import argparse
import functools
import json
from pathlib import Path
from typing import Any

import torch

from benchmark.tabular.tabiclv2.runtime import make_data, measure
from sdm.models import TabICLv2


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    core = TabICLv2(task="classification", device="cuda").models[
        "classification"
    ]
    report: list[dict[str, Any]] = []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        for n, c in [(128, 16), (8192, 64)]:
            _, x, y = make_data(n, c, "numerical", 0, 2)
            fn = functools.partial(core, x, y[:, : n * 3 // 4], num_classes=10)
            wall = measure(fn, 7)
            with torch.profiler.profile(
                activities=[
                    torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA,
                ]
            ) as p:
                for _ in range(10):
                    fn()
                torch.cuda.synchronize()
            gpu = [
                e
                for e in p.events()
                if e.device_type == torch.autograd.DeviceType.CUDA
            ]
            active = sum(e.device_time_total for e in gpu) / 1000 / 10
            kernels: dict[str, float] = {}
            for e in gpu:
                kernels[e.name] = (
                    kernels.get(e.name, 0) + e.device_time_total / 1000 / 10
                )
            row = {
                "rows": n,
                "columns": c,
                "steady_wall": wall,
                "profiled_cuda_active_ms_per_call": active,
                "profiled_cuda_events_per_call": len(gpu) / 10,
                "kernels_ms": sorted(kernels.items(), key=lambda x: -x[1])[
                    :15
                ],
            }
            report.append(row)
            print(json.dumps(row), flush=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
