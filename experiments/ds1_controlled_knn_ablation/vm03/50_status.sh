#!/usr/bin/env bash
# Progress of both arms (read-only). Usage: bash 50_status.sh   (or: watch -n 60 bash 50_status.sh)
source "$(dirname "$0")/common.sh"
$PY - "$RUNS" <<'EOF'
import os, sys, json, pickle, time, numpy as np
runs = sys.argv[1]
for arm in ('off', 'on'):
    d = os.path.join(runs, 'knn_' + arm)
    if not os.path.isdir(d):
        print(f'knn_{arm}: not started'); continue
    if os.path.exists(os.path.join(d, 'DONE.json')):
        j = json.load(open(os.path.join(d, 'DONE.json')))
        print(f'knn_{arm}: DONE after {j["completed_epochs"]} epochs  final MLL {j["final_mll_mean"]:.3f} ± {j["final_mll_std"]:.3f}'
              + ('' if j['completed_epochs'] == 300 else '   <-- NOT the 300-epoch run')); continue
    try:
        h = pickle.load(open(os.path.join(d, 'history.pkl'), 'rb'))
    except Exception:
        print(f'knn_{arm}: started, no completed epoch yet'); continue
    r = h[-1]; w = [x['epoch_wall_s'] for x in h[-10:]]
    eta = (300 - len(h)) * np.mean(w) / 3600
    rej = sum(x['n_updates_rejected'] for x in h)
    age = (time.time() - os.path.getmtime(os.path.join(d, 'history.pkl'))) / 60
    print(f'knn_{arm}: {len(h)}/300 epochs | last: T={r["temperature"]:.3f} loss {r["loss_mean"]:.4g} logZ {r["log_Z"]:.1f} '
          f'MLL {r.get("mll", float("nan")):.2f} meanR {r.get("mean_R", float("nan")):.2f} '
          f'sampled score {r.get("sampled_log_score_mean", float("nan")):.0f} edge@bound {r.get("edge_at_bound_frac", float("nan")):.3f} '
          f'| rejected {rej} | {np.mean(w)/60:.2f} min/epoch | ETA {eta:.1f} h | last epoch {age:.1f} min ago')
EOF
tmux has-session -t "$TMUX_SESSION" 2>/dev/null && echo "tmux session $TMUX_SESSION: running" || echo "tmux session $TMUX_SESSION: not running"
tail -n 2 "$RUNS/gpu_monitor.csv" 2>/dev/null | sed 's/^/gpu (time,other-user contention,util,own,other): /' || true
