#!/usr/bin/env bash
# Launch BOTH 300-epoch arms SEQUENTIALLY (knn_off, then knn_on) in a detached tmux session, plus a GPU monitor.
# Refuses to start if the config proof / tests / smoke reports are missing or failed.
# A contended GPU does not change the trained results, only the timings: by default the launch is refused while the
# GPU is contended; ALLOW_CONTENDED=1 launches anyway and every timing is then labelled contended in the report.
source "$(dirname "$0")/common.sh"
V=$ABL/vm03
need() { [ -s "$1" ] || { echo "missing $1 -> run the earlier steps first"; exit 1; }; }
need "$REPORTS/vm03_config_comparison.json"; need "$REPORTS/vm03_tests/pytest_ablation.txt"; need "$REPORTS/vm03_tests/train_checks.txt"
need "$REPORTS/vm03_tests/ds1_smoke_gpu_summary.json"
$PY - "$REPORTS" <<'EOF' || exit 1
import json, sys
r = sys.argv[1]
c = json.load(open(f'{r}/vm03_config_comparison.json'))
ok = c['equality_proof']['passed'] and c['specification_checks']['all_passed']
ok &= ' passed' in open(f'{r}/vm03_tests/pytest_ablation.txt').read() and 'failed' not in open(f'{r}/vm03_tests/pytest_ablation.txt').read()
ok &= 'ALL TRAIN CHECKS PASSED' in open(f'{r}/vm03_tests/train_checks.txt').read()
ok &= json.load(open(f'{r}/vm03_tests/ds1_smoke_gpu_summary.json'))['passed']
for k in ('True', 'False'):
    ok &= open(f'{r}/vm03_tests/historical_equivalence_knn{k}.txt').read().strip().endswith('EQUIVALENT')
print('pre-launch gates:', 'PASSED' if ok else 'FAILED'); sys.exit(0 if ok else 1)
EOF
$PY "$ABL/tools/gpu_contention.py" 0 > "$REPORTS/gpu_state_at_launch.json" || true
line=$($PY "$ABL/tools/gpu_monitor_line.py" 0); echo "gpu now (time,other-user contention,util,own,other): $line"
if [ "$(echo "$line" | cut -d, -f2)" != "False" ]; then
  echo "GPU is used by another user (see $REPORTS/gpu_state_at_launch.json)."
  [ "${ALLOW_CONTENDED:-0}" = 1 ] || { echo "Not launching. Re-run later, or ALLOW_CONTENDED=1 (timings will be marked contended)."; exit 1; }
fi
export PY=$(command -v "$PY")          # absolute interpreter of the active (phylogfn) env, inherited by tmux
echo "python: $PY ($($PY -c 'import torch;print(torch.__version__)'))"
mkdir -p "$RUNS"
tmux has-session -t "$TMUX_SESSION" 2>/dev/null && { echo "tmux session $TMUX_SESSION exists; attach with: tmux attach -t $TMUX_SESSION"; exit 1; }
tmux new-session -d -s "$TMUX_SESSION" -n train "PY=$PY bash -c 'bash $V/run_arm.sh off && bash $V/run_arm.sh on; echo SEQUENCE FINISHED rc=\$?; exec bash'"
tmux new-window -t "$TMUX_SESSION" -n gpumon "PY=$PY bash -c '[ -f $RUNS/gpu_monitor.csv ] || echo unix_time,contended_by_other_users,util_median,own_procs,other_procs > $RUNS/gpu_monitor.csv; while true; do $PY $ABL/tools/gpu_monitor_line.py 0 >> $RUNS/gpu_monitor.csv; sleep 600; done'"
echo "launched in tmux session '$TMUX_SESSION' (windows: train, gpumon)"
echo "attach: tmux attach -t $TMUX_SESSION    detach: Ctrl+b then d    status: bash $V/50_status.sh"
