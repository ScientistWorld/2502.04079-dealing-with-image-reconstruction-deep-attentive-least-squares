#!/bin/bash
# Weaker variant: reference DEAL truncated to 5 outer (mask-update) iterations instead of <=60.
#   bash redteam/variant_weaker_5_outer/run.sh [generate|score|all] [device]
set -e
cd /home/user
source redteam/common.sh
HERE="$RT/variant_weaker_5_outer"
PHASE="${1:-all}"; DEV="${2:-cuda:0}"
SRC="$HERE/artifacts/deal_bsd68"
if [ "$PHASE" = generate ] || [ "$PHASE" = all ]; then
  python redteam/lib/ref_pipeline.py --device "$DEV" --seed 1 --n-out 5 --out-dir "redteam/variant_weaker_5_outer/artifacts/deal_bsd68"
fi
if [ "$PHASE" = score ] || [ "$PHASE" = all ]; then
  rt_begin
  if rt_run_complete "$SRC"; then rt_score_run "$HERE/result" "$SRC"; else echo "incomplete"; fi
fi
