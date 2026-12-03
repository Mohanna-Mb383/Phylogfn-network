#!/usr/bin/env bash
# Supervisor for ONE arm: starts the run (fresh) or resumes it after its last completed epoch; retries on crashes.
# Never starts a second process on the same run directory.  Usage: run_arm.sh off|on
source "$(dirname "$0")/common.sh"
ARM=$1
unset PHYLOGFN_EVAL_CHUNK   # smoke-only memory knob; never active in the real runs
sleep_retry=${SLEEP_RETRY:-60}
RUN=$RUNS/knn_$ARM
CFG=$CFGDIR/ds1_knn_$ARM.yaml
LOCK=$RUN.lock
mkdir -p "$RUNS"
exec 9>"$LOCK"; flock -n 9 || { echo "arm $ARM already running (lock $LOCK)"; exit 1; }
MAX_RETRIES=${MAX_RETRIES:-5}
for attempt in $(seq 0 "$MAX_RETRIES"); do
  if [ -f "$RUN/DONE.json" ]; then echo "[$(date -Is)] arm $ARM complete"; exit 0; fi
  if [ -f "$RUN/train_state.pt" ]; then MODE="--resume"; else MODE=""; fi
  echo "[$(date -Is)] arm $ARM attempt $attempt ${MODE:-fresh start}" | tee -a "$RUN.supervisor.log"
  set +e
  ( cd "$SRC" && PHYLOGFN_MAX_CONSEC_REJECT=50 PHYLOGFN_MAX_EPOCH_REJECT_FRAC=0.25 \
      $PY train_net.py "$CFG" "$DS1" "$RUN" --run-dir $MODE --quiet --device="$DEVICE" --init-state "$CFGDIR/init_state.pt" ) \
      >> "$RUN.training.log" 2>&1
  rc=$?
  set -e
  echo "[$(date -Is)] arm $ARM exited with $rc" | tee -a "$RUN.supervisor.log"
  if [ -f "$RUN/DONE.json" ]; then exit 0; fi
  if grep -q "TrainingFrozenError" "$RUN.training.log"; then
    echo "arm $ARM stopped by UpdateMonitor (repeated rejected updates): NOT retried automatically" | tee -a "$RUN.supervisor.log"; exit 2
  fi
  sleep "$sleep_retry"
done
echo "arm $ARM failed after $MAX_RETRIES retries" | tee -a "$RUN.supervisor.log"; exit 3
