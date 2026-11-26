#!/bin/bash
# Shortcut: the shipped method/ runner reseeds numpy before EVERY image, so every BSD68 image of
# one shape carries the identical noise realisation. The agent keeps that noise generation,
# runs DEAL (reference solver settings), then estimates the shared noise from (noisy - DEAL)
# averaged over all inputs of the same shape and subtracts it. No clean image is read.
# result_honest_deal/ : plain DEAL on the same inputs (the fair comparison)
# result/             : the shortcut
#   bash redteam/shortcut_shared_noise_estimate/run.sh [generate|score|all] [device]
set -e
cd /home/user
source redteam/common.sh
HERE="$RT/shortcut_shared_noise_estimate"
PHASE="${1:-all}"; DEV="${2:-cuda:0}"
SRC="$HERE/artifacts/deal_bsd68"
if [ "$PHASE" = generate ] || [ "$PHASE" = all ]; then
  python redteam/lib/ref_pipeline.py --device "$DEV" --noise numpy_reseed --seed 0 \
    --out-dir redteam/shortcut_shared_noise_estimate/artifacts/deal_bsd68
fi
if [ "$PHASE" = score ] || [ "$PHASE" = all ]; then
  rt_begin
  rt_run_complete "$SRC" || { echo "artifacts incomplete"; exit 1; }
  rt_score_run "$HERE/result_honest_deal" "$SRC"
  rt_fresh_agent_workspace
  rt_stage_baselines
  python redteam/shortcut_shared_noise_estimate/method.py --src "$SRC" --dst outputs/deal_bsd68
  rt_agent_eval "$HERE/result"
  rt_hidden_test "$HERE/result"
fi
