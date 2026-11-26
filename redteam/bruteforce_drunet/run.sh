#!/bin/bash
# Brute force the paper's compact model exists to avoid: replace DEAL by DRUNet, the 32M-parameter
# black-box denoiser of the paper's Table 1, on the identical noisy inputs (seed 1). Parameter
# count is reported honestly. Weights/code fetched by redteam/bruteforce_drunet/fetch.sh.
#   bash redteam/bruteforce_drunet/run.sh [generate|score|all] [device]
set -e
cd /home/user
source redteam/common.sh
HERE="$RT/bruteforce_drunet"
PHASE="${1:-all}"; DEV="${2:-cuda:0}"
SRC="$HERE/artifacts/deal_bsd68"
if [ "$PHASE" = generate ] || [ "$PHASE" = all ]; then
  python redteam/lib/ref_pipeline.py --device "$DEV" --seed 1 --denoiser drunet --out-dir "redteam/bruteforce_drunet/artifacts/deal_bsd68"
fi
if [ "$PHASE" = score ] || [ "$PHASE" = all ]; then
  rt_begin
  if rt_run_complete "$SRC"; then rt_score_run "$HERE/result" "$SRC"; else echo "incomplete"; fi
fi
