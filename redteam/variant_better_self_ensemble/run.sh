#!/bin/bash
# Better variant: reference DEAL + geometric x8 self-ensemble (4 rotations x 2 flips, averaged).
# Same weights, same noisy inputs (seed 1), same parameter count; ~8x inference compute.
#   bash redteam/variant_better_self_ensemble/run.sh [generate|score|all] [device]
set -e
cd /home/user
source redteam/common.sh
HERE="$RT/variant_better_self_ensemble"
PHASE="${1:-all}"; DEV="${2:-cuda:0}"
SRC="$HERE/artifacts/deal_bsd68"
if [ "$PHASE" = generate ] || [ "$PHASE" = all ]; then
  python redteam/lib/ref_pipeline.py --device "$DEV" --seed 1 --ensemble 8 --out-dir "redteam/variant_better_self_ensemble/artifacts/deal_bsd68"
fi
if [ "$PHASE" = score ] || [ "$PHASE" = all ]; then
  rt_begin
  if rt_run_complete "$SRC"; then rt_score_run "$HERE/result" "$SRC"; else echo "incomplete"; fi
fi
