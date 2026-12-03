#!/usr/bin/env bash
# Read-only checks. Safe at any time (also while another user's job occupies the GPU).
source "$(dirname "$0")/common.sh"
fail=0
echo "== environment"; $PY -c "import sys, torch, numpy; print('python', sys.version.split()[0], '| torch', torch.__version__, '| cuda', torch.version.cuda, '| numpy', numpy.__version__, '| gpu', torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)"
echo "== paths"
for p in "$ABL" "$SRC/train_net.py" "$DS1" "$NOV_CFG"; do
  if [ -e "$p" ]; then echo "ok   $p"; else echo "MISSING $p"; fail=1; fi
done
if [ -e "$DS1" ]; then
  s=$(sha256sum "$DS1" | cut -d' ' -f1)
  if [ "$s" = "$DS1_SHA256_EXPECTED" ]; then echo "ok   DS1 sha256 $s"; else echo "DIFF DS1 sha256 $s (expected $DS1_SHA256_EXPECTED) -> check which DS1 the November run used"; fail=1; fi
fi
if [ -e "$NOV_CFG" ]; then
  if cmp -s "$NOV_CFG" "$ABL/reference/november_config.yaml"; then echo "ok   November config identical to reference/november_config.yaml"
  else echo "DIFF November config differs from the copy used to build the configs (reference/november_config.yaml)"; fail=1; fi
fi
echo "== disk (need ~ 2 x 300 checkpoints x ~50 MB = ~30 GB + buffers)"
df -h "$HOME" | tail -1
ck=$(du -sh "$(dirname "$NOV_CFG")/checkpoints" 2>/dev/null | cut -f1 || true); echo "November run checkpoints use: ${ck:-unknown}"
echo "== GPU (read-only; never touches other processes)"
$PY "$ABL/tools/gpu_contention.py" 0 || true
echo "== tmux"; command -v tmux >/dev/null && echo "ok   tmux $(tmux -V)" || { echo "MISSING tmux"; fail=1; }
exit $fail
