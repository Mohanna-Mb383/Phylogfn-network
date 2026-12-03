#!/usr/bin/env bash
# All CPU tests. Safe while the GPU is busy (~10-20 min).
source "$(dirname "$0")/common.sh"
mkdir -p "$REPORTS/vm03_tests"
cd "$ABL"
# (a) correctness: sampling distributions, log P_F, support, TB residual, gradients, KNN-off neutrality
ABL_SOURCE="$SRC" ABL_CFG="$CFGDIR/ds1_knn_on.yaml" $PY -m pytest -q tests/test_ablation.py 2>&1 | tee "$REPORTS/vm03_tests/pytest_ablation.txt"
# (b) real train_net.py: identical init in both arms, exact resume, 0 rejected updates
bash tests/run_train_checks.sh "$PY" "$ABL/_work/train_checks" 2>&1 | tail -30 | tee "$REPORTS/vm03_tests/train_checks.txt"
# (c) historical mode == November code (bitwise), KNN on and off
mkdir -p "$ABL/_work/ref" && tar xzf reference/november_code_snapshot.tgz -C "$ABL/_work/ref"
for knn in True False; do
  for r in ref canon; do
    R="$ABL/_work/ref/code_snapshot"; [ $r = canon ] && R="$SRC"
    $PY tools/rollout_fingerprint.py "$R" "$NOV_CFG" "$DS1" "$ABL/_work/fp_${r}_$knn.pt" --ckpt "$CFGDIR/init_state.pt" --batches 2 --opt-step --device cpu \
        --set GFN.TRAINING_DATA_LOADER.GFN_BATCH_SIZE 6 GFN.TRAINING_DATA_LOADER.BEST_STATE_BATCH_SIZE 6 ENV.NETWORK.KNN.ENABLED $knn > /dev/null
  done
  $PY tools/compare_fingerprints.py "$ABL/_work/fp_ref_$knn.pt" "$ABL/_work/fp_canon_$knn.pt" --rtol 0 --grad-rtol 0 > "$REPORTS/vm03_tests/historical_equivalence_knn$knn.txt" || true
  echo "historical-mode equivalence KNN=$knn: $(tail -n1 "$REPORTS/vm03_tests/historical_equivalence_knn$knn.txt")"
done
# (d) k-NN candidate coverage on DS1
$PY tools/knn_candidate_coverage.py --source "$SRC" --cfg "$CFGDIR/ds1_knn_on.yaml" --seqs "$DS1" --out "$REPORTS/knn_candidate_coverage.json" > /dev/null
echo "coverage -> $REPORTS/knn_candidate_coverage.json"
