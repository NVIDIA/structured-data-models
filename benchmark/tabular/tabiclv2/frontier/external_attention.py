# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Benchmark external attention, including first calls at unseen lengths."""

import argparse
import dataclasses
import importlib
import importlib.metadata
import json
import os
import platform
import statistics
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.nn.attention import SDPBackend, sdpa_kernel


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--backend",
        choices=["torch", "fa4", "fa4-fixed", "flashinfer"],
        required=True,
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--tile", type=int, nargs=2)
    parser.add_argument(
        "--rows",
        type=int,
        nargs="+",
        default=[
            1024,
            8192,
            8209,
            10007,
            16387,
            50000,
            50017,
            100000,
            100019,
            8192,
        ],
    )
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_fp16_accumulation = False
    report: dict[str, Any] = {
        "environment": {
            "backend": args.backend,
            "torch": torch.__version__,
            "torch_revision": torch.version.git_version,
            "threads": torch.get_num_threads(),
            "cache_environment": {
                key: value
                for key, value in os.environ.items()
                if key.startswith(
                    ("FLASHINFER_", "FLASH_ATTENTION_", "CUTE_DSL_")
                )
            },
            "cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(),
            "gpu": torch.cuda.get_device_name(),
            "capability": torch.cuda.get_device_capability(),
            "python": platform.python_version(),
            "packages": {
                name: importlib.metadata.version(name)
                for name in (
                    "flash-attn-4",
                    "flashinfer-python",
                    "nvidia-cutlass-dsl",
                    "apache-tvm-ffi",
                )
            },
            "args": vars(args) | {"output": str(args.output)},
            "precision": (
                "FP16 inputs/output; FP32 accumulation; dense attention"
            ),
        },
        "benchmark_source": Path(__file__).read_text(),
        "cases": [],
    }
    compiles: list[dict[str, Any]] = []
    config: Any = None
    selected_config: Any = None

    def misses() -> int:
        return 0

    if args.backend.startswith("fa4"):
        interface = importlib.import_module("flash_attn.cute.interface")
        cute = importlib.import_module("cutlass.cute")
        original_compile = cute.compile
        original_config = interface._get_fwd_config

        def compile_kernel(*pos: Any, **kw: Any) -> Any:
            start = time.perf_counter()
            result = original_compile(*pos, **kw)
            compiles.append({"host_ms": 1000 * (time.perf_counter() - start)})
            return result

        def select_config(**kw: Any) -> Any:
            nonlocal selected_config
            result = original_config(**kw)
            if args.tile is not None and kw["config"] is None:
                kw["config"] = dataclasses.replace(
                    result[0], tile_m=args.tile[0], tile_n=args.tile[1]
                )
                result = original_config(**kw)
            selected_config = result[0]
            return result

        cute.compile = compile_kernel
        interface._get_fwd_config = select_config

        def attention(q: Tensor, k: Tensor, v: Tensor) -> Tensor:
            result = interface.flash_attn_func(
                q, k, v, causal=False, config=config
            )
            return result[0] if isinstance(result, tuple) else result

    elif args.backend == "flashinfer":
        prefill = importlib.import_module("flashinfer.prefill")

        def misses() -> int:
            return prefill.get_single_prefill_module.cache_info().misses

        def attention(q: Tensor, k: Tensor, v: Tensor) -> Tensor:
            return prefill.single_prefill_with_kv_cache(
                q[0],
                k[0],
                v[0],
                causal=False,
                backend="fa2",
                use_fp16_qk_reduction=False,
            ).unsqueeze(0)

    else:

        def attention(q: Tensor, k: Tensor, v: Tensor) -> Tensor:
            return F.scaled_dot_product_attention(
                q.transpose(1, 2),
                k.transpose(1, 2),
                v.transpose(1, 2),
            ).transpose(1, 2)

    args.output.parent.mkdir(parents=True, exist_ok=True)

    def save() -> None:
        args.output.write_text(
            json.dumps(report, indent=2, default=str) + "\n"
        )

    with torch.inference_mode(), sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        for rows in args.rows:
            keys = rows * 3 // 4
            q = torch.randn(1, rows, 8, 64, device="cuda", dtype=torch.float16)
            k = torch.randn(1, keys, 8, 64, device="cuda", dtype=torch.float16)
            v = torch.randn_like(k)
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)
            start_event.record()
            end_event.record()
            torch.cuda.synchronize()
            row: dict[str, Any] = {
                "rows": rows,
                "keys": keys,
                "heads": 8,
                "head_dim": 64,
            }
            before = len(compiles)
            before_misses = misses()
            try:
                start = time.perf_counter()
                actual = attention(q, k, v)
                launch = time.perf_counter()
                torch.cuda.synchronize()
                row.update(
                    first_call_host_ms=1000 * (launch - start),
                    first_call_wall_ms=1000 * (time.perf_counter() - start),
                    cute_compiles=compiles[before:],
                    flashinfer_module_cache_misses=misses() - before_misses,
                )
                if selected_config is not None:
                    row["config"] = dataclasses.asdict(selected_config)
                    if args.backend == "fa4-fixed" and config is None:
                        config = selected_config
                reference = F.scaled_dot_product_attention(
                    q.transpose(1, 2),
                    k.transpose(1, 2),
                    v.transpose(1, 2),
                ).transpose(1, 2)
                delta = actual.float() - reference.float()
                row["max_abs_vs_torch"] = delta.abs().max().item()
                row["rms_vs_torch"] = delta.square().mean().sqrt().item()
                torch.testing.assert_close(
                    actual, reference, rtol=4e-3, atol=4e-3
                )
                del actual, reference, delta
                for _ in range(2):
                    attention(q, k, v)
                torch.cuda.synchronize()
                gpu, wall, host = [], [], []
                for _ in range(args.repeats):
                    torch.cuda.synchronize()
                    start_event.record()
                    start = time.perf_counter()
                    result = attention(q, k, v)
                    launched = time.perf_counter()
                    end_event.record()
                    torch.cuda.synchronize()
                    wall.append(1000 * (time.perf_counter() - start))
                    host.append(1000 * (launched - start))
                    gpu.append(start_event.elapsed_time(end_event))
                    del result
                row.update(
                    median_ms=statistics.median(wall),
                    samples_ms=wall,
                    gpu_median_ms=statistics.median(gpu),
                    gpu_samples_ms=gpu,
                    host_median_ms=statistics.median(host),
                    host_samples_ms=host,
                )
            except (RuntimeError, ValueError, AssertionError) as error:
                row["error"] = repr(error)
            report["cases"].append(row)
            save()
            print(json.dumps(row, default=str), flush=True)
            del q, k, v
    save()


if __name__ == "__main__":
    main()
