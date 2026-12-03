#!/usr/bin/env bash
# DS1 smoke for BOTH arms through the real train_net.py (CPU here; on vm03 pass --device=cuda via DEV=cuda).
# Reduced only in steps/batch/evaluation size; temperature reaches 1.0 and ε its end value within the run.
# Usage: bash tests/run_ds1_smoke.sh <python> <outdir> [cpu|cuda]
set -euo pipefail
PY=${1:-python}; OUT=${2:-/tmp/abl_ds1_smoke}; DEV=${3:-cpu}
[ "$DEV" = cpu ] && export PHYLOGFN_EVAL_CHUNK=${PHYLOGFN_EVAL_CHUNK:-16}   # low-RAM CPU only (changes the random stream); GPU smoke uses the default 256
A=$(cd "$(dirname "$0")/.." && pwd); SRC=$A/source
DS1=${DS1:-$SRC/dataset/benchmark_datasets/DS1.pickle}
rm -rf "$OUT"; mkdir -p "$OUT"
TIMEV=""; [ -x /usr/bin/time ] && TIMEV="/usr/bin/time -v"
SMALL="GFN.TRAINING_DATA_LOADER.EPOCHS_NUM 2 GFN.TRAINING_DATA_LOADER.STEPS_PER_EPOCH 2 GFN.TRAINING_DATA_LOADER.GFN_BATCH_SIZE 4 \
GFN.TRAINING_DATA_LOADER.BEST_STATE_BATCH_SIZE 4 GFN.MODEL.EVALUATION.STATES_NUM 3 GFN.MODEL.EVALUATION.TRAJECTORIES_PER_STATES 3 \
GFN.MODEL.EVALUATION.EVALUATION_FREQ 1 GFN.MODEL.EVALUATION_FINAL_MLL_REPEATS 2 \
GFN.TRAINING_DATA_LOADER.TEMPERATURE_ANNEALING.T 1 GFN.TRAINING_DATA_LOADER.EXPLORATION.T 1"
for arm in off on; do
  $PY $A/tools/derive_config.py $A/configs/ds1_knn_$arm.yaml $OUT/ds1_smoke_$arm.yaml $SMALL >/dev/null
  ( cd $SRC && $TIMEV $PY train_net.py $OUT/ds1_smoke_$arm.yaml $DS1 $OUT/knn_$arm --run-dir --quiet \
      --device=$DEV --init-state $A/configs/init_state.pt ) > $OUT/knn_$arm.log 2>&1 || { echo "arm $arm FAILED"; tail -30 $OUT/knn_$arm.log; exit 1; }
done
$PY - "$OUT" <<'PYEOF'
import sys, json, pickle, numpy as np, os, re
out = sys.argv[1]; res = {}
for arm in ('off', 'on'):
    h = pickle.load(open(f'{out}/knn_{arm}/history.pkl', 'rb'))
    log = open(f'{out}/knn_{arm}.log').read()
    rss = re.search(r'Maximum resident set size \(kbytes\): (\d+)', log)
    res[arm] = {'epochs': len(h), 'temperatures': [r['temperature'] for r in h], 'loss_mean': [r['loss_mean'] for r in h],
                'accepted': sum(r['n_updates_accepted'] for r in h), 'rejected': sum(r['n_updates_rejected'] for r in h),
                'mll': [r.get('mll') for r in h], 'pearsonr': [r.get('pearsonr') for r in h],
                'pearsonr_common': [r.get('pearsonr_common') for r in h], 'mean_R': [r.get('mean_R') for r in h],
                'edge_at_bound_frac': [r.get('edge_at_bound_frac') for r in h], 'edge_scale_max': [r.get('edge_scale_max') for r in h],
                'final_mlls': pickle.load(open(f'{out}/knn_{arm}/final_mlls.p', 'rb')),
                'init_sha': json.load(open(f'{out}/knn_{arm}/run_meta.json'))['initial_params_sha256'],
                'done': os.path.exists(f'{out}/knn_{arm}/DONE.json'), 'epoch_wall_s': [r['epoch_wall_s'] for r in h],
                'peak_gpu_MB': [r.get('peak_gpu_MB') for r in h], 'peak_rss_MB': int(rss.group(1)) / 1024 if rss else None}
ok = all(r['done'] and r['rejected'] == 0 and all(np.isfinite(r['loss_mean'])) and r['temperatures'][-1] == 1.0 for r in res.values())
ok &= res['off']['init_sha'] == res['on']['init_sha']
res['passed'] = bool(ok)
json.dump(res, open(f'{out}/ds1_smoke_summary.json', 'w'), indent=1, default=str)
print(json.dumps(res, indent=1, default=str)); print('DS1 SMOKE PASSED' if ok else 'DS1 SMOKE FAILED')
sys.exit(0 if ok else 1)
PYEOF
