# Shared settings for the vm03 scripts (sourced, not executed).
# Paths below are the ones given for vm03; every script verifies them before use.
set -euo pipefail
export ABL=${ABL:-$HOME/ds1_controlled_knn_ablation}            # this bundle, unpacked here
export SRC=$ABL/source                                          # the ONE canonical implementation used by both arms
export CFGDIR=$ABL/configs
export RUNS=$ABL/runs/seed_1
export REPORTS=$ABL/reports
export FIGS=$ABL/figures
export DS1=${DS1:-$HOME/phylogfn/dataset/benchmark_datasets/DS1.pickle}
export NOV_CFG=${NOV_CFG:-$HOME/knn_fix_runs/ds1_knn_free_gpu_20261123_093107/20261123_093129_ds1_knn_300/config.yaml}
export DS1_SHA256_EXPECTED=dbdaed72f67b69058b8f6208dd0ac7e55c89878e88108da08dc3f450b1ae729c   # DS1.pickle in the GitHub repository
export TMUX_SESSION=${TMUX_SESSION:-ds1_ablation}
export PY=${PY:-python}
export DEVICE=${DEVICE:-cuda}
