# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

r"""Speed and correctness sweep of 8-bit attention on synthetic tables.

One JSON line per (model, context rows, query rows, columns, backend). Models
are built and run with the settings of ``benchmark/tabular/model.py``. The
8-bit backends are forced on at every shape. Fit does not depend on the query
rows, so one fit per repeat serves every query size and the fit numbers are
repeated on each query row of the same (context rows, columns).
"""

import argparse
import functools
import gc
import json
import os
import statistics
import subprocess
import time
import threading
import traceback
import zlib
from collections import Counter
from pathlib import Path
from typing import Any

import torch

import sdm
from benchmark.tabular.compile import use_64bit_indices
from benchmark.tabular.fp8 import KV_CACHE_FORMATS
from sdm.nn.attention_backend import (
    FP8AttentionBackend,
    SageAttentionBackend,
    TorchAttentionBackend,
)

MODELS: dict[str, dict[str, Any]] = {
    # name, estimators and autocast dtype of SDM*Model in model.py.
    "kumo": {
        "name": "KumoTabular-Large",
        "num_estimators": 16,
        "autocast": torch.float16,
        "make": lambda backend, device, **kwargs: sdm.models.KumoTabular(
            task="classification",
            size="large",
            attention_backend={"icl": backend},
            device=device,
            **kwargs,
        ),
    },
    "tabiclv2": {
        "name": "TabICLv2",
        "num_estimators": 8,
        "autocast": torch.float16,
        "make": lambda backend, device, **kwargs: sdm.models.TabICLv2(
            task="classification",
            attention_backend={"icl": backend},
            device=device,
            **kwargs,
        ),
    },
    "tabfm": {
        "name": "TabFM",
        "num_estimators": 32,
        "autocast": torch.bfloat16,
        "make": lambda backend, device, **kwargs: sdm.models.TabFM(
            task="classification",
            accept_license=True,
            attention_backend={"icl": backend},
            device=device,
            **kwargs,
        ),
    },
}
BACKENDS = ("torch", "fp8", "fp8_dynamic", "sage")
# fp8_dynamic reads the same K/V cache format as fp8 (not in main's map).
KV_CACHE_FORMATS = KV_CACHE_FORMATS | {"fp8_dynamic": KV_CACHE_FORMATS["fp8"]}

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--model", choices=tuple(MODELS), required=True)
parser.add_argument("--contexts", type=int, nargs="+", default=[1024, 8192, 131072])
parser.add_argument("--queries", type=int, nargs="+", default=[1, 128, 1024, 8192, 16384])
parser.add_argument("--columns", type=int, nargs="+", default=[10, 50, 100, 500])
parser.add_argument("--backends", nargs="+", default=None, choices=BACKENDS)
parser.add_argument("--repeats", type=int, default=3)
parser.add_argument("--slow-seconds", type=float, default=240.0, help="If the untimed warm-up of a (context, columns, backend) takes longer, time one repeat only.")
parser.add_argument("--warmup-context-cap", type=int, default=None, help="Warm up on at most this many context rows.")
parser.add_argument("--cooldown-min-context", type=int, default=None, help="For contexts >= this, wait for the GPU to be below --cooldown-temp before each timed op (max --cooldown-max-s) and record thermal state.")
parser.add_argument("--cooldown-temp", type=float, default=50.0)
parser.add_argument("--cooldown-max-s", type=float, default=180.0)
parser.add_argument("--compile", action="store_true", help="Compile predictions; the untimed warm-up compiles, and a compile in a timed call fails it.")
parser.add_argument("--sha", required=True)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
if args.backends is None:
    args.backends = [b for b in BACKENDS if b != "fp8_dynamic" or args.model == "kumo"]

os.environ["SDM_ENABLE_CATEGORY_CHECKS"] = "0"  # As in tabarena/main.py.
if args.compile:
    use_64bit_indices()
device = torch.device("cuda")
spec = MODELS[args.model]
GPU_NAME = torch.cuda.get_device_name(device)
GPU_UUID = str(torch.cuda.get_device_properties(device).uuid)
GPU_INDEX = os.environ.get("CUDA_VISIBLE_DEVICES", "?")

# Count calls of each attention backend to see which one really ran.
calls: Counter[str] = Counter()
for cls in (TorchAttentionBackend, FP8AttentionBackend, SageAttentionBackend):
    original = cls.forward

    def counted(self, *a, _o=original, **k):
        calls[type(self).__name__] += 1
        return _o(self, *a, **k)

    cls.forward = counted


def gpu_state() -> dict[str, Any]:
    fields = [
        "clocks.sm", "clocks.max.sm", "clocks.mem", "temperature.gpu",
        "power.draw", "clocks_throttle_reasons.active", "utilization.gpu",
    ]
    out = subprocess.run(
        ["nvidia-smi", "-i", f"GPU-{GPU_UUID.removeprefix('GPU-')}",
         f"--query-gpu={','.join(fields)}", "--format=csv,noheader,nounits"],
        capture_output=True, text=True,
    ).stdout.strip().split(", ")
    return dict(zip(fields, out)) if len(out) == len(fields) else {"raw": out}


COOL = {"on": False}


def smi() -> tuple[float, float, int]:
    f = "clocks.sm,temperature.gpu,clocks_throttle_reasons.active"
    out = subprocess.run(
        ["nvidia-smi", "-i", f"GPU-{GPU_UUID.removeprefix('GPU-')}", f"--query-gpu={f}", "--format=csv,noheader,nounits"],
        capture_output=True, text=True,
    ).stdout.strip().split(", ")
    return float(out[0]), float(out[1]), int(out[2], 16)


def wait_cool() -> tuple[float, float]:
    start = time.time()
    while True:
        temp = smi()[1]
        if temp < args.cooldown_temp or time.time() - start > args.cooldown_max_s:
            return temp, round(time.time() - start, 1)
        time.sleep(3)


def gib(value: int) -> float:
    return round(value / 2**30, 3)


def make_features(rows: int, cols: int, generator: torch.Generator) -> sdm.TableTensor:
    numerical = torch.randn(rows, cols, generator=generator, device=device)
    code = torch.empty(rows, 0, dtype=torch.int32, device=device)
    return sdm.TableTensor(
        columns={
            "numerical": [f"num_{i}" for i in range(cols)],
            "categorical": [],
        },
        numerical=numerical,
        categorical=sdm.CategoricalTensor(code=code, categories=[]),
    )


def make_labels(x: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """A learnable binary target, so probabilities are confident."""
    k = min(x.size(1), 10)
    w = torch.randn(k, generator=torch.Generator(device).manual_seed(7), device=device)
    z = x[:, :k] @ w
    if x.size(1) > 1:
        z = z + 0.5 * x[:, 0] * x[:, 1]
    z = z + 0.5 * torch.randn(z.shape, generator=generator, device=device)
    return (z > 0).long()


def target(labels: torch.Tensor) -> sdm.TableTensor:
    return sdm.TableTensor(
        columns={"categorical": ["target"]},
        categorical=sdm.CategoricalTensor(
            code=labels.int().unsqueeze(-1),
            categories=[torch.arange(2, device=device)],
        ),
    )


def timed(fn):
    thermal: dict[str, Any] = {}
    samples: list[tuple[float, float, int]] = []
    stop = threading.Event()
    if COOL["on"]:
        thermal["start_temp_c"], thermal["cooldown_wait_s"] = wait_cool()

        def poll():
            while not stop.is_set():
                samples.append(smi())
                stop.wait(1.0)

        thread = threading.Thread(target=poll, daemon=True)
        thread.start()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.reset_peak_host_memory_stats()
    try:
        open("/proc/self/clear_refs", "w").write("5")  # Reset the peak RSS.
    except OSError:
        pass
    base = torch.cuda.memory_allocated()
    before = Counter(calls)
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)
    start = time.perf_counter()
    start_event.record()
    result = fn()
    end_event.record()
    torch.cuda.synchronize()
    wall = time.perf_counter() - start
    if COOL["on"]:
        stop.set()
        thread.join()
        if samples:
            thermal |= {
                "mean_sm_clock_mhz": round(statistics.mean(x[0] for x in samples)),
                "max_temp_c": max(x[1] for x in samples),
                "throttle_bits_or": hex(functools.reduce(lambda a, b: a | b, (x[2] for x in samples))),
                "n_samples": len(samples),
            }
    host = torch.cuda.host_memory_stats()
    rss = [int(line.split()[1]) for line in open("/proc/self/status") if line.startswith("VmHWM")]
    return {
        "host": {
            "pinned_allocated_peak_gib": gib(host.get("allocated_bytes.peak", 0)),
            "pinned_allocated_end_gib": gib(host.get("allocated_bytes.current", 0)),
            "pinned_reserved_peak_gib": gib(host.get("reserved_bytes.peak", 0)),
            "process_rss_peak_gib": round(rss[0] / 2**20, 2) if rss else None,
        },
        "thermal": thermal,
        "s": wall,
        "cuda_s": start_event.elapsed_time(end_event) / 1000,
        "peak_alloc": gib(torch.cuda.max_memory_allocated()),
        "peak_reserved": gib(torch.cuda.max_memory_reserved()),
        "base_alloc": gib(base),
        "calls": dict(Counter(calls) - before),
    }, result


models: dict[str, Any] = {}


def get_model(backend: str):
    if backend not in models:
        compilation = {"compilation_config": sdm.models.CompilationConfig()} if args.compile else {}
        models[backend] = spec["make"](backend, device, **compilation)
    return models[backend]


def free_host_cache(model) -> None:
    """Drop the fitted K/V cache and its pinned host memory (TabFM offloads it)."""
    model._cache = None
    gc.collect()
    torch.cuda.synchronize()
    torch._C._host_emptyCache()


def do_fit(model, backend, x, y):
    free_host_cache(model)
    def fn():
        with torch.autocast("cuda", spec["autocast"]):
            model.fit(
                x=x,
                y=y,
                recipe=model.default_recipe(),
                num_estimators=spec["num_estimators"],
                # As SDMModel._estimator_batch_size with a K/V cache.
                estimator_batch_size=(
                    spec["num_estimators"]
                    if x.size(-2) <= 2_000 and x.size(-2) * x.size(-1) < 50_000
                    else 1
                ),
                generator=torch.Generator(device).manual_seed(0),
                kv_cache_format=KV_CACHE_FORMATS.get(backend),
            )

    return timed(fn)[0]


def do_predict(model, x_query):
    def fn():
        with torch.inference_mode(), torch.autocast("cuda", spec["autocast"]):
            return model.predict(x_query).numerical.float().cpu()

    return timed(fn)


def med(values):
    return round(statistics.median(values), 4) if values else None


done_keys: set[tuple] = set()
if args.output.exists():
    for line in args.output.read_text().splitlines():
        r = json.loads(line)
        done_keys.add((r["context_rows"], r["columns"], r["backend"]))


def emit(row: dict[str, Any]) -> None:
    row = {
        "model": spec["name"],
        "sha": args.sha,
        "gpu": GPU_NAME,
        "gpu_uuid": GPU_UUID,
        "cuda_visible_devices": GPU_INDEX,
        "torch": torch.__version__,
        "num_estimators": spec["num_estimators"],
        "autocast": str(spec["autocast"]),
        "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
        **row,
    }
    print(json.dumps(row), flush=True)
    with open(args.output, "a") as f:
        f.write(json.dumps(row) + "\n")


def err(e: BaseException) -> dict[str, Any]:
    return {
        "type": type(e).__name__,
        "message": str(e)[:400],
        "traceback_tail": traceback.format_exc().splitlines()[-6:],
    }


for ctx in args.contexts:
    for cols in args.columns:
        qmax = max(args.queries)
        seed = zlib.crc32(f"{ctx}x{cols}".encode())
        gen = torch.Generator(device).manual_seed(seed)
        x = make_features(ctx, cols, gen)
        y_labels = make_labels(x.numerical, gen)
        y = target(y_labels)
        x_test_full = make_features(qmax, cols, gen)
        y_test = make_labels(x_test_full.numerical, gen)
        COOL["on"] = args.cooldown_min_context is not None and ctx >= args.cooldown_min_context
        reference: dict[int, torch.Tensor] = {}
        for backend in args.backends:
            if (ctx, cols, backend) in done_keys:
                continue
            base_row = {"context_rows": ctx, "columns": cols, "backend": backend}
            for other in models.values():
                other.to("cpu")  # Keep one network on the GPU for fair peak memory.
            model = get_model(backend).to(device)
            # Warm-up outside the measurement: a full untimed fit and every predict.
            wctx = min(ctx, args.warmup_context_cap or ctx)
            cool_on, COOL["on"] = COOL["on"], False
            torch.compiler.set_stance("default")
            try:
                t0 = time.perf_counter()
                wx = x if wctx == ctx else x[:wctx]
                wy = y if wctx == ctx else target(y_labels[:wctx])
                do_fit(model, backend, wx, wy)
                for q in args.queries:
                    do_predict(model, x_test_full[:q])
                warm_s = time.perf_counter() - t0
                COOL["on"] = cool_on
                if args.compile:
                    torch.compiler.set_stance("fail_on_recompile")
            except Exception as e:
                COOL["on"] = cool_on
                for q in args.queries:
                    emit({**base_row, "query_rows": q, "status": "error", "stage": "warmup", "error": err(e)})
                free_host_cache(model)
                torch.cuda.empty_cache()
                continue
            repeats = args.repeats if warm_s <= args.slow_seconds else 1
            fits: list[dict] = []
            preds: dict[int, list[dict]] = {q: [] for q in args.queries}
            probs: dict[int, list[torch.Tensor]] = {q: [] for q in args.queries}
            errors: dict[int, dict] = {}
            fit_error = None
            state_fit = state_pred = None
            for rep in range(repeats):
                try:
                    fits.append(do_fit(model, backend, x, y))
                except Exception as e:
                    fit_error = {"stage": "fit", **err(e)}
                    torch.cuda.empty_cache()
                    break
                state_fit = gpu_state()
                for q in args.queries:
                    try:
                        stats, p = do_predict(model, x_test_full[:q])
                        preds[q].append(stats)
                        probs[q].append(p)
                    except Exception as e:
                        errors[q] = {"stage": "predict", **err(e)}
                        torch.cuda.empty_cache()
                state_pred = gpu_state()
            for q in args.queries:
                row = {**base_row, "query_rows": q, "warmup_s": round(warm_s, 2), "repeats": len(fits)}
                if fit_error is not None:
                    emit({**row, "status": "error", **fit_error})
                    continue
                row |= {
                    "fit_s": med([f["s"] for f in fits]),
                    "fit_s_all": [round(f["s"], 4) for f in fits],
                    "fit_cuda_s": med([f["cuda_s"] for f in fits]),
                    "fit_peak_allocated_gib": max(f["peak_alloc"] for f in fits),
                    "fit_peak_reserved_gib": max(f["peak_reserved"] for f in fits),
                    "fit_base_allocated_gib": fits[0]["base_alloc"],
                    "fit_attention_calls": fits[0]["calls"],
                    "fit_shared_across_query_rows": True,
                    "gpu_after_fit": state_fit,
                    "fit_thermal": [f["thermal"] for f in fits],
                    "fit_host_memory": [f["host"] for f in fits],
                }
                if q in errors:
                    emit({**row, "status": "error", **errors[q]})
                    continue
                ps = preds[q]
                row |= {
                    "predict_s": med([p["s"] for p in ps]),
                    "predict_s_all": [round(p["s"], 4) for p in ps],
                    "predict_cuda_s": med([p["cuda_s"] for p in ps]),
                    "predict_peak_allocated_gib": max(p["peak_alloc"] for p in ps),
                    "predict_peak_reserved_gib": max(p["peak_reserved"] for p in ps),
                    "predict_base_allocated_gib": ps[0]["base_alloc"],
                    "predict_attention_calls": ps[0]["calls"],
                    "gpu_after_predict": state_pred,
                    "predict_thermal": [p["thermal"] for p in ps],
                    "predict_host_memory": [p["host"] for p in ps],
                }
                p0 = probs[q][0]
                labels_q = y_test[:q].cpu()
                correctness = {
                    "finite": bool(torch.isfinite(p0).all()),
                    "accuracy": round(float((p0.argmax(-1) == labels_q).float().mean()), 5),
                    "run_to_run_max_abs_diff": (
                        float((probs[q][-1] - p0).abs().max()) if len(probs[q]) > 1 else None
                    ),
                }
                if backend == "torch":
                    reference[q] = p0
                elif q in reference:
                    d = (p0 - reference[q]).abs()
                    correctness |= {
                        "vs_torch_max_abs_diff": float(d.max()),
                        "vs_torch_mean_abs_diff": float(d.mean()),
                        "vs_torch_argmax_agreement": float((p0.argmax(-1) == reference[q].argmax(-1)).float().mean()),
                    }
                emit({**row, "status": "ok", "correctness": correctness})
            free_host_cache(model)
            probs.clear()
            gc.collect()
            torch.cuda.empty_cache()
        del x, y, x_test_full, reference
        gc.collect()
        torch.cuda.empty_cache()
