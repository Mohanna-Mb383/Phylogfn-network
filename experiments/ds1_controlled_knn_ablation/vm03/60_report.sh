#!/usr/bin/env bash
# Figures + report from whatever exists now (labelled PARTIAL until both arms have 300 verified epochs). Read-only on runs.
source "$(dirname "$0")/common.sh"
mkdir -p "$FIGS" "$REPORTS"
$PY "$ABL/tools/make_figures.py" --runs "$RUNS" --out "$FIGS"
$PY "$ABL/tools/make_report.py" --abl "$ABL" --runs "$RUNS" --out "$REPORTS/ablation_report"
# integrity manifest of everything small that the report is based on (checkpoints listed by hash too, not copied)
( cd "$RUNS" && find -L . -maxdepth 2 -type f \( -name '*.json' -o -name '*.pkl' -o -name '*.p' -o -name '*.yaml' -o -name '*.jsonl' \) | sort | xargs -r sha256sum ) > "$REPORTS/run_outputs_sha256.txt"
( cd "$RUNS" && find -L . -path '*checkpoints/*.pt' | sort | xargs -r sha256sum ) > "$REPORTS/checkpoints_sha256.txt"
echo "report: $REPORTS/ablation_report.md   figures: $FIGS"
