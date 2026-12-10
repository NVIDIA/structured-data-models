#!/usr/bin/env bash
# Usage: guard.sh GPU_INDEX OUTDIR PID_FILE_OF_RUN   Telemetry every 30 s; kill the run if a thermal slowdown counter turns non-zero.
GPU=$1; OUT=$2; RUNPID=$3
mkdir -p "$OUT"
[ -f "$OUT/telemetry.csv" ] || echo "time,temp_c,sm_clock_mhz,power_w,util_pct,mem_used_mib,throttle_active,sw_thermal_us,hw_thermal_us" > "$OUT/telemetry.csv"
while kill -0 "$(cat "$RUNPID")" 2>/dev/null; do
  perf=$(nvidia-smi -i "$GPU" -q -d PERFORMANCE)
  sw=$(echo "$perf" | awk '/SW Thermal Slowdown/ && /us/ {print $5}')
  hw=$(echo "$perf" | awk '/HW Thermal Slowdown/ && /us/ {print $5}')
  q=$(nvidia-smi -i "$GPU" --query-gpu=temperature.gpu,clocks.sm,power.draw,utilization.gpu,memory.used,clocks_throttle_reasons.active --format=csv,noheader,nounits | tr -d ' ')
  echo "$(date -u +%FT%TZ),$q,$sw,$hw" >> "$OUT/telemetry.csv"
  if [ "${sw:-0}" != 0 ] || [ "${hw:-0}" != 0 ]; then
    echo "THERMAL COUNTER NON-ZERO sw=$sw hw=$hw at $(date -u +%FT%TZ); stopping run" | tee -a "$OUT/ABORTED"
    pkill -TERM -P "$(cat "$RUNPID")" ; kill -TERM "$(cat "$RUNPID")"; exit 1
  fi
  sleep 30
done
