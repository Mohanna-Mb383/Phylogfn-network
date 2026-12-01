#!/usr/bin/env bash
# READ-ONLY probe of the November checkpoints 195..235 (tests the scale-saturation / clip-atom hypothesis for the
# historical TB loss of ~2.1e8). Uses the GPU lightly for a few minutes; run it before or after the long runs.
# Nothing is written inside the November run directory.
source "$(dirname "$0")/common.sh"
NOV_RUN=$(dirname "$NOV_CFG")
$PY "$ABL/tools/diagnose_november_divergence.py" --source "$SRC" --cfg "$NOV_CFG" --seqs "$DS1" \
    --ckpt-dir "$NOV_RUN/checkpoints" --epochs "${EPOCHS:-195-235}" --n "${N:-256}" --device "$DEVICE" \
    --out "$REPORTS/november_divergence.json" | tee "$REPORTS/november_divergence.log"
