#!/usr/bin/env bash
# Usage: run.sh GPU_INDEX ROOT OUTDIR [precheck]
# Interleaved fp8 base-vs-PR sweep of KumoTabular-Large on one GPU, eager (no --compile), 3 repeats.
# Block order per (context, columns): even blocks base then PR, odd blocks PR then base.
set -uo pipefail
GPU=$1; ROOT=$2; OUT=$3; MODE=${4:-full}
BASE_SHA=c4a064f050dc9852643e2ea72e872fee0fec4b09
PR_SHA=57215aaefc036e01dc020fbb8589e664378f843f
export PATH="$HOME/.local/bin:$PATH" CUDA_VISIBLE_DEVICES=$GPU PYTHONUNBUFFERED=1
mkdir -p "$OUT/logs"
# Refuse a GPU that ever thermal-throttled.
while pgrep -f benchmark.tabular.synthetic.sweep >/dev/null; do sleep 5; done  # let a running arm finish
perf=$(nvidia-smi -i "$GPU" -q -d PERFORMANCE)
echo "$perf" > "$OUT/performance_before_restart.txt"
echo "$perf" | awk '/Thermal Slowdown/ && /us/ && $5!=0 {bad=1} END{exit bad}' || { echo "GPU $GPU has non-zero thermal counters; abort"; exit 2; }
nvidia-smi --query-compute-apps=pid,used_gpu_memory --format=csv > "$OUT/compute_apps_before.txt"
if [ "$MODE" = precheck ]; then CTX="1024 4096 8192 131072"; COLS="10"; REP=1; else CTX="1024 4096 8192 131072"; COLS="10 50 100 500"; REP=3; fi
echo $$ > "$OUT/run.pid"
"$ROOT/guard.sh" "$GPU" "$OUT" "$OUT/run.pid" &
i=0
for ctx in 131072 8192; do for cols in $COLS; do
  if [ $((i % 2)) -eq 0 ]; then order="base pr"; else order="pr base"; fi
  for arm in $order; do
    [ -f "$OUT/ABORTED" ] && exit 3
    done_n=$(grep -h "\"context_rows\": $ctx, \"columns\": $cols," "$OUT/fp8_$arm.jsonl" 2>/dev/null | grep -c '"query_rows": 1024')
    [ "$done_n" -ge 1 ] && continue
    sha=$BASE_SHA; [ $arm = pr ] && sha=$PR_SHA
    echo "$(date -u +%FT%TZ) block $i ctx=$ctx cols=$cols arm=$arm" >> "$OUT/progress.log"
    (cd "$ROOT/$arm" && .venv/bin/python -m benchmark.tabular.synthetic.sweep --model kumo --backends fp8 \
      --contexts $ctx --columns $cols --queries 1 128 1024 --repeats $REP --fit-once \
      --cooldown-min-context 131072 --cooldown-temp 50 --cooldown-max-s 180 \
      --sha $sha --output "$OUT/fp8_$arm.jsonl" --save-probs "$OUT/probs/$arm") > "$OUT/logs/${ctx}x${cols}_$arm.log" 2>&1
    echo "$(date -u +%FT%TZ) done ctx=$ctx cols=$cols arm=$arm rc=$?" >> "$OUT/progress.log"
  done
  i=$((i+1))
done; done
echo finished > "$OUT/DONE"
