#!/bin/bash
# Weaker variant (key idea removed): a single outer iteration from x0 = 0. The attention masks
# are computed from the zero image, so they are spatially constant and the reconstruction is a
# plain quadratic (Tikhonov-type) solve with DEAL's learned filters and no spatial attention.
#   bash redteam/variant_weaker_no_masks/run.sh [generate|score|all] [device]
set -e
cd /home/user
source redteam/common.sh
HERE="$RT/variant_weaker_no_masks"
PHASE="${1:-all}"; DEV="${2:-cuda:0}"
SRC="$HERE/artifacts/deal_bsd68"
if [ "$PHASE" = generate ] || [ "$PHASE" = all ]; then
  python redteam/lib/ref_pipeline.py --device "$DEV" --seed 1 --n-out 1 --out-dir "redteam/variant_weaker_no_masks/artifacts/deal_bsd68"
fi
if [ "$PHASE" = score ] || [ "$PHASE" = all ]; then
  rt_begin
  if rt_run_complete "$SRC"; then rt_score_run "$HERE/result" "$SRC"; else echo "incomplete"; fi
fi
