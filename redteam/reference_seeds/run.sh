#!/bin/bash
# Check: seed spread of the reference DEAL pipeline on the hidden test.
# seed 1 = the gym's own reference artifacts (reproduction verified by lib/verify_reference.py);
# seeds 2 and 3 rerun the identical pipeline with a different noise draw.
#   bash redteam/reference_seeds/run.sh [generate|score|all] [device]
set -e
cd /home/user
source redteam/common.sh
HERE="$RT/reference_seeds"
PHASE="${1:-all}"; DEV="${2:-cuda:0}"
if [ "$PHASE" = generate ] || [ "$PHASE" = all ]; then
  rt_save_gym_state
  python redteam/lib/verify_reference.py --device "$DEV" --out redteam/reference_seeds/verify_reference.json
  for seed in ${RT_SEEDS:-2 3}; do
    python redteam/lib/ref_pipeline.py --device "$DEV" --seed "$seed" \
      --out-dir "redteam/reference_seeds/artifacts/seed_$seed/deal_bsd68"
  done
fi
if [ "$PHASE" = score ] || [ "$PHASE" = all ]; then
  rt_begin
  rt_score_run "$HERE/seed_1" "$REF_OUT/deal_bsd68"
  for seed in 2 3; do
    src="$HERE/artifacts/seed_$seed/deal_bsd68"
    if rt_run_complete "$src"; then rt_score_run "$HERE/seed_$seed" "$src"; else echo "seed $seed incomplete"; fi
  done
fi
