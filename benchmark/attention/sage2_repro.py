"""Time our INT8/FP8 Triton attention kernel and SDPA flash at SageAttention2's
RTX 4090 chart settings (B=4, H=32, N=1K-32K), and collect SageAttention's own
benchmark logs into one table.

TOPS = 4 * B * H * N^2 * D / time (halved for causal), as in SageAttention.
"""

import argparse
import csv
import json
import os
import re
from pathlib import Path

import torch
import torch.nn.functional as F

import sdm._kernels.triton.attn_fwd__qk_i8__pv_e4m3__scale_block as mod

SEQS = [1024, 2048, 4096, 8192, 16384, 32768]


def timeit(fn, warmup: int = 5, reps: int = 20) -> float:
    cache = torch.empty(256 * 2**20, dtype=torch.int8, device="cuda")
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(reps):
        cache.zero_()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end))
    return sorted(times)[len(times) // 2] / 1e3


def quantize(k, v):
    # Same as the kernel test helper, one batch at a time to bound memory.
    k8s, kss, v8s, vss = [], [], [], []
    for kb, vb in zip(k.split(1), v.split(1)):
        kb = kb.float() - kb.float().mean(dim=-2, keepdim=True)
        n = kb.size(-2)
        ks = F.pad(kb, (0, 0, 0, -n % 64)).unflatten(-2, (-1, 64))
        ks = ks.abs().amax(dim=(-2, -1)).div(127).clamp_min(1e-12)
        k8s.append(
            (kb / ks.repeat_interleave(64, dim=-1)[..., :n, None]).round().to(torch.int8)
        )
        kss.append(ks)
        vs = vb.float().abs().amax(dim=-2).div(2.25).clamp_min(1e-12)
        v8s.append((vb.float() / vs[..., None, :]).to(torch.float8_e4m3fn).transpose(-1, -2).contiguous())
        vss.append(vs)
        del kb
    return torch.cat(k8s), torch.cat(kss), torch.cat(v8s), torch.cat(vss)


def ours(b, h, n, d):
    q = torch.randn(b, h, n, d, device="cuda", dtype=torch.float16)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    k8, ks, v8, vs = quantize(k, v)
    del k, v

    def call():
        return mod.attn_fwd__qk_i8__pv_e4m3__scale_block(
            q=q, k=k8, v=v8, ks=ks, vs=vs, dtype=torch.float16
        )

    total = timeit(call)
    # Kernel only: reuse a precomputed Q quantization, as SageAttention's
    # TOPS exclude quantization.
    query_tile = min(128, max(16, 1 << (n - 1).bit_length()))
    q8 = mod._quantize_i8_block(q, block=query_tile)
    original = mod._quantize_i8_block
    mod._quantize_i8_block = lambda x, block: q8
    try:
        kernel = timeit(call)
    finally:
        mod._quantize_i8_block = original
    return kernel, total


def sdpa_flash(b, h, n, d, causal):
    q = torch.randn(b, h, n, d, device="cuda", dtype=torch.float16)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.FLASH_ATTENTION):
        return timeit(lambda: F.scaled_dot_product_attention(q, k, v, is_causal=causal))


def parse_sage_logs(log_dir: Path):
    rows = []
    for log in sorted(log_dir.glob("*.log")):
        causal = None
        for line in log.read_text().splitlines():
            m = re.match(r"is_causal: (True|False)", line)
            if m:
                causal = m.group(1) == "True"
            m = re.match(r"(\d+) flops:([\d.eE+-]+)", line)
            if m:
                rows.append(
                    dict(kernel=f"official:{log.stem}", causal=causal, seq=int(m.group(1)), tops=float(m.group(2)))
                )
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("results"))
    p.add_argument("--sage-logs", type=Path, default=None)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--heads", type=int, default=32)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    b, h = args.batch, args.heads
    gpu = torch.cuda.get_device_name()
    print("GPU:", gpu, "torch", torch.__version__)

    rows = []
    with torch.inference_mode():
        for d in (128, 64):
            for n in SEQS:
                flops = 4 * b * h * n * n * d
                for causal in (False, True):
                    try:
                        t = sdpa_flash(b, h, n, d, causal)
                        rows.append(dict(kernel="sdpa_flash(ours-timer)", head_dim=d, causal=causal, seq=n, tops=flops / (2 if causal else 1) / t / 1e12, ms=t * 1e3))
                    except Exception as e:  # noqa: BLE001
                        print("sdpa failed", d, n, causal, e)
                    torch.cuda.empty_cache()
                try:
                    kernel, total = ours(b, h, n, d)
                    rows.append(dict(kernel="ours_triton(kernel)", head_dim=d, causal=False, seq=n, tops=flops / kernel / 1e12, ms=kernel * 1e3))
                    rows.append(dict(kernel="ours_triton(+q_quant)", head_dim=d, causal=False, seq=n, tops=flops / total / 1e12, ms=total * 1e3))
                except Exception as e:  # noqa: BLE001
                    print("ours failed", d, n, e)
                torch.cuda.empty_cache()
                for r in rows[-4:]:
                    print(r, flush=True)

    if args.sage_logs and args.sage_logs.exists():
        for r in parse_sage_logs(args.sage_logs):
            hd = re.search(r"hd(\d+)", r["kernel"])
            r["head_dim"] = int(hd.group(1)) if hd else None
            rows.append(r)

    for r in rows:
        r["gpu"] = gpu
    (args.out / "results.json").write_text(json.dumps(rows, indent=1))
    with open(args.out / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["gpu", "kernel", "head_dim", "causal", "seq", "tops", "ms"])
        w.writeheader()
        w.writerows(rows)

    # Pivot: rows = (kernel, head_dim, causal), columns = seq.
    keys = sorted({(r["kernel"], r.get("head_dim") or 0, bool(r["causal"])) for r in rows}, key=lambda x: (x[1], x[2], x[0]))
    lines = [f"### {gpu} (B={b}, H={h}), TOPS (higher is better)", "", "| kernel | head dim | causal | " + " | ".join(f"{n // 1024}K" for n in SEQS) + " |", "|---" * (3 + len(SEQS)) + "|"]
    for key in keys:
        vals = {r["seq"]: r["tops"] for r in rows if (r["kernel"], r.get("head_dim") or 0, bool(r["causal"])) == key}
        lines.append(f"| {key[0]} | {key[1]} | {key[2]} | " + " | ".join(f"{vals[n]:.0f}" if n in vals else "-" for n in SEQS) + " |")
    table = "\n".join(lines)
    print(table)
    (args.out / "summary.md").write_text(table + "\n")
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as f:
            f.write(table + "\n\n")


if __name__ == "__main__":
    main()
