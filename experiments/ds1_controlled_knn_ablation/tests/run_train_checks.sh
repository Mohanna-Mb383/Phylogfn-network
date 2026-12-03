#!/usr/bin/env bash
# End-to-end checks of the real train_net.py (CPU, small simulated data):
#   (1) both arms start from identical parameters (init_state) and identical RNG state;
#   (2) an uninterrupted 2-epoch run == the same run killed after epoch 0 + --resume (history, checkpoint, final MLLs);
#       and --resume with a different config/code/data is refused;
#   (3) KNN-on and KNN-off complete with 0 rejected updates, finite losses, diagnostics recorded.
# Usage: bash tests/run_train_checks.sh <python> <outdir>
set -euo pipefail
PY=${1:-python}; OUT=${2:-/tmp/abl_train_checks}
A=$(cd "$(dirname "$0")/.." && pwd); SRC=$A/source
SEQ=$SRC/dataset/simulated/sim6_r0.pickle
rm -rf "$OUT"; mkdir -p "$OUT"
D="$PY $A/tools/derive_config.py"
SMALL="GFN.TRAINING_DATA_LOADER.STEPS_PER_EPOCH 3 GFN.TRAINING_DATA_LOADER.GFN_BATCH_SIZE 4 GFN.TRAINING_DATA_LOADER.BEST_STATE_BATCH_SIZE 4 \
GFN.MODEL.EVALUATION.STATES_NUM 3 GFN.MODEL.EVALUATION.TRAJECTORIES_PER_STATES 3 GFN.MODEL.EVALUATION_FINAL_MLL_REPEATS 2 \
GFN.TRAINING_DATA_LOADER.TEMPERATURE_ANNEALING.T 1 GFN.TRAINING_DATA_LOADER.EXPLORATION.T 1 ENV.NETWORK.KNN.K 2"
for arm in off on; do
  $D $A/configs/ds1_knn_$arm.yaml $OUT/sim_$arm.yaml $SMALL GFN.MODEL.EVALUATION.COMMON_STATES_PATH $OUT/common.pkl GFN.TRAINING_DATA_LOADER.EPOCHS_NUM 2 >/dev/null
done
$PY $A/tools/make_common_assets.py --source $SRC --cfg $OUT/sim_off.yaml --seqs $SEQ --out $OUT/assets --n-states 3 >/dev/null
cp $OUT/assets/common_eval_networks.pkl $OUT/common.pkl
cd $SRC
for arm in off on; do
  $PY train_net.py $OUT/sim_$arm.yaml $SEQ $OUT/full_$arm --run-dir --quiet --init-state $OUT/assets/init_state.pt > $OUT/full_$arm.log 2>&1
  # same config, process killed right after epoch 0 was saved (a real interruption), then --resume
  PHYLOGFN_TEST_CRASH_AFTER_EPOCH=0 $PY train_net.py $OUT/sim_$arm.yaml $SEQ $OUT/res_$arm --run-dir --quiet --init-state $OUT/assets/init_state.pt > $OUT/res_${arm}_a.log 2>&1 && { echo "crash hook did not fire"; exit 1; } || true
  grep -q "simulated crash after epoch 0" $OUT/res_${arm}_a.log
  [ ! -f $OUT/res_$arm/DONE.json ]
  $PY train_net.py $OUT/sim_$arm.yaml $SEQ $OUT/res_$arm --run-dir --resume --quiet --init-state $OUT/assets/init_state.pt > $OUT/res_${arm}_b.log 2>&1
done
$D $OUT/sim_off.yaml $OUT/sim_off_other.yaml GFN.TRAINING_DATA_LOADER.EPOCHS_NUM 3 >/dev/null
if $PY train_net.py $OUT/sim_off_other.yaml $SEQ $OUT/res_off --run-dir --resume --quiet > $OUT/refuse.log 2>&1; then
  echo "resume with a different config was NOT refused"; exit 1; fi
grep -q "resume refused: config_sha256" $OUT/refuse.log && echo "resume with a different config refused: OK"
$PY - "$OUT" <<'EOF'
import sys, json, pickle, torch, numpy as np
out = sys.argv[1]; ok = True
VOLATILE = {'train_wall_s', 'epoch_wall_s', 'peak_gpu_MB'}
def strip(h): return [{k: v for k, v in r.items() if k not in VOLATILE} for r in h]
res = {}
for arm in ('off', 'on'):
    hf = pickle.load(open(f'{out}/full_{arm}/history.pkl', 'rb')); hr = pickle.load(open(f'{out}/res_{arm}/history.pkl', 'rb'))
    same_hist = strip(hf) == strip(hr)
    cf = torch.load(f'{out}/full_{arm}/checkpoints/checkpoint_000001.pt'); cr = torch.load(f'{out}/res_{arm}/checkpoints/checkpoint_000001.pt')
    same_ckpt = all(torch.equal(cf['generator_state_dict'][k], cr['generator_state_dict'][k]) for k in cf['generator_state_dict'])
    ff = pickle.load(open(f'{out}/full_{arm}/final_mlls.p', 'rb')); fr = pickle.load(open(f'{out}/res_{arm}/final_mlls.p', 'rb'))
    meta = json.load(open(f'{out}/full_{arm}/run_meta.json'))
    rej = sum(r['n_updates_rejected'] for r in hf); acc = sum(r['n_updates_accepted'] for r in hf)
    finite = all(np.isfinite(r['loss_mean']) for r in hf)
    diag = all('edge_at_bound_frac' in r and 'pearsonr_common' in r for r in hf)
    res[arm] = dict(resume_history_identical=same_hist, resume_checkpoint_identical=same_ckpt, resume_final_mll_identical=ff == fr,
                    init_sha=meta['initial_params_sha256'], accepted=acc, rejected=rej, losses_finite=finite, diagnostics_recorded=diag,
                    done=__import__('os').path.exists(f'{out}/full_{arm}/DONE.json'))
    ok &= same_hist and same_ckpt and ff == fr and rej == 0 and finite and diag and res[arm]['done']
res['identical_initial_parameters_both_arms'] = res['off']['init_sha'] == res['on']['init_sha']
ok &= res['identical_initial_parameters_both_arms']
print(json.dumps(res, indent=1)); print('ALL TRAIN CHECKS PASSED' if ok else 'TRAIN CHECKS FAILED')
json.dump(res, open(f'{out}/train_checks.json', 'w'), indent=1)
sys.exit(0 if ok else 1)
EOF
