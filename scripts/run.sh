#!/bin/bash
# Compute job: reproduce the reference end to end (baselines, DEAL on train + test, train and test
# evaluation, validation). DEAL steps are resumable, so existing outputs are reused.
# This job also rescores the hardening sandboxes with the final evaluator, then deletes the
# sandboxes that hold clean test strips.
set -u
cd "$(dirname "$0")/.."
bash scripts/reproduce.sh
rc=$?
if [ -d redteam/hardening/runs ]; then
  python redteam/hardening/score_runs.py > redteam/hardening/logs/score_final.log 2>&1
  tail -n 40 redteam/hardening/logs/score_final.log
  rm -rf redteam/hardening/runs/shortcut_lookup_clean_exact/outputs redteam/hardening/runs/shortcut_lookup_clean_dither/outputs
fi
python validate.py --compare --post-design | tail -n 25
exit $rc
