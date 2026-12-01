#!/usr/bin/env bash
# Regenerate the canonical/derived configs with vm03 paths, re-create the shared assets on vm03 and check that they are
# bit-identical to the shipped ones (determinism across machines). CPU only; safe while the GPU is busy.
source "$(dirname "$0")/common.sh"
mkdir -p "$REPORTS" "$CFGDIR/regenerated"
( cd "$SRC" && find . -name '*.py' | sort | xargs sha256sum ) > "$REPORTS/source_sha256_manifest.txt"
sha256sum "$DS1" "$NOV_CFG" > "$REPORTS/input_sha256.txt"
# 1. configs (equality proof must pass)
$PY "$ABL/tools/make_configs.py" --source "$SRC" --november "$NOV_CFG" --seqs "$DS1" \
    --common-states "$CFGDIR/common_eval_networks.pkl" --out "$CFGDIR" --report "$REPORTS/vm03_config_comparison.json"
# 2. shared assets re-created on vm03 into configs/regenerated, compared with the shipped ones
$PY "$ABL/tools/make_common_assets.py" --source "$SRC" --cfg "$CFGDIR/ds1_knn_off.yaml" --seqs "$DS1" --out "$CFGDIR/regenerated" > /dev/null
if [ ! -f "$CFGDIR/init_state.pt" ]; then        # git checkout (no binary assets): adopt the regenerated ones
  cp "$CFGDIR/regenerated/init_state.pt" "$CFGDIR/regenerated/common_eval_networks.pkl" "$CFGDIR/regenerated/common_assets.json" "$CFGDIR/"
  echo "adopted regenerated assets; expected params sha256 (bundle): 4d2d726f38d85148533dc56ddebb1c46f5e330614f850dd52612949474bc3716"
fi
$PY - "$CFGDIR" <<'EOF'
import json, sys
c = sys.argv[1]
ship = json.load(open(f'{c}/common_assets.json')); reg = json.load(open(f'{c}/regenerated/common_assets.json'))
same_init = ship['init_state']['params_sha256'] == reg['init_state']['params_sha256']
same_nets = ship['common_eval_networks']['sha256'] == reg['common_eval_networks']['sha256']
print('init_state parameters identical to shipped:', same_init, '| common eval networks identical:', same_nets)
print('KNN-on strict load:', reg['knn_on_compatibility'])
if not same_init or not same_nets:
    print('NOTE: vm03 regenerates different assets (library/RNG differences). Both arms use the SHIPPED files, so the arms'
          ' remain matched; record this in the report.')
EOF
sha256sum "$CFGDIR"/*.yaml "$CFGDIR/init_state.pt" "$CFGDIR/common_eval_networks.pkl" | tee "$REPORTS/config_and_asset_sha256.txt"
