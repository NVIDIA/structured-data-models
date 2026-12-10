# Usage: python analyze.py OUTDIR  -> writes runtime_grid.csv and prints speedup tables
import csv, json, statistics, sys
from pathlib import Path
import torch
O = Path(sys.argv[1])
rows = []
for arm in ("base", "pr"):
    for l in open(O / f"fp8_{arm}.jsonl"):
        r = json.loads(l)
        rows.append((arm, r))
out = []
index = {}
for arm, r in rows:
    key = (r["context_rows"], r["columns"], r["query_rows"])
    d = dict(arm=f"fp8_{'base' if arm == 'base' else 'pr'}", context_rows=key[0], query_rows=key[2], columns=key[1], status=r["status"],
             fit_s=r.get("fit_s"), predict_s=r.get("predict_s"), predict_s_all=r.get("predict_s_all"),
             split_launches=(r.get("predict_attention_calls") or {}).get("fp8_split_kernel", 0),
             accuracy=(r.get("correctness") or {}).get("accuracy"), protocol=r.get("protocol", "repeated_fit"),
             fit_peak_gib=r.get("fit_peak_allocated_gib"), predict_peak_gib=r.get("predict_peak_allocated_gib"),
             max_abs_prob_diff_vs_base="", argmax_agreement_vs_base="")
    if arm == "pr":
        a, b = O / "probs/pr" / f"{key[0]}_{key[1]}_fp8_{key[2]}.pt", O / "probs/base" / f"{key[0]}_{key[1]}_fp8_{key[2]}.pt"
        if a.exists() and b.exists():
            p, q = torch.load(a), torch.load(b)
            d["max_abs_prob_diff_vs_base"] = float((p - q).abs().max())
            d["argmax_agreement_vs_base"] = float((p.argmax(-1) == q.argmax(-1)).float().mean())
    out.append(d)
    index[(arm,) + key] = d
with open(O / "runtime_grid.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(out[0]))
    w.writeheader(); w.writerows(out)
print("ctx q | speedup median [min,max] over columns | fit ratio median | max prob diff (max over cols) | min argmax agree | split launches (PR)")
shapes = sorted({(k[1], k[3]) for k in index if k[0] == "pr"})
for ctx, q in shapes:
    sp, fr, md, ag, sl, cols = [], [], [], [], [], []
    for k, d in index.items():
        if k[0] != "pr" or k[1] != ctx or k[3] != q: continue
        b = index.get(("base",) + k[1:])
        if not b or d["status"] != "ok" or b["status"] != "ok": continue
        cols.append(k[2]); sp.append(b["predict_s"] / d["predict_s"]); fr.append(b["fit_s"] / d["fit_s"])
        if d["max_abs_prob_diff_vs_base"] != "": md.append(d["max_abs_prob_diff_vs_base"]); ag.append(d["argmax_agreement_vs_base"])
        sl.append(d["split_launches"] > 0)
    if sp:
        print(f"{ctx:>7} {q:>5} | {statistics.median(sp):.3f} [{min(sp):.3f},{max(sp):.3f}] n={len(sp)} | {statistics.median(fr):.2f} | {max(md, default=float('nan')):.2e} | {min(ag, default=float('nan')):.4f} | split in {sum(sl)}/{len(sl)} cols")
