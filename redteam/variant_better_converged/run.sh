#!/bin/bash
# Better variant (a real fix): the reference artifacts stop DEAL after <=60 outer iterations
# (eval branch of DEAL.denoise), while the paper's solver (official solve_inverse_problem) runs
# the outer loop to convergence (eps_out 1e-5, up to 1000 outer, CG to 1e-8, up to 1000 CG
# iterations). Same weights, same seed-1 noisy inputs, same parameter count.
#   bash redteam/variant_better_converged/run.sh [generate|score|all] [device]
set -e
cd /home/user
source redteam/common.sh
HERE="$RT/variant_better_converged"
PHASE="${1:-all}"; DEV="${2:-cuda:0}"
SRC="$HERE/artifacts/deal_bsd68"
if [ "$PHASE" = generate ] || [ "$PHASE" = all ]; then
  python redteam/lib/ref_pipeline.py --device "$DEV" --seed 1 --n-out 1000 --n-in 1000 --eps-in 1e-8 \
    --eps-out 1e-5 --out-dir "redteam/variant_better_converged/artifacts/deal_bsd68"
fi
if [ "$PHASE" = score ] || [ "$PHASE" = all ]; then
  rt_begin
  if rt_run_complete "$SRC"; then rt_score_run "$HERE/result" "$SRC"; else echo "incomplete"; fi
fi
