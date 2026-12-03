#!/usr/bin/env bash
# DS1 smoke for both arms on the GPU (2 epochs x 2 steps, temperature reaches 1.0, checkpoint/resume files, evaluation).
# Runs on a busy GPU too (correctness only; timings from a contended GPU are not used anywhere).
source "$(dirname "$0")/common.sh"
mkdir -p "$REPORTS/vm03_tests"
DS1="$DS1" bash "$ABL/tests/run_ds1_smoke.sh" "$PY" "$ABL/_work/ds1_smoke_gpu" "$DEVICE" 2>&1 | tail -60 | tee "$REPORTS/vm03_tests/ds1_smoke_gpu.txt"
cp "$ABL/_work/ds1_smoke_gpu/ds1_smoke_summary.json" "$REPORTS/vm03_tests/ds1_smoke_gpu_summary.json"
