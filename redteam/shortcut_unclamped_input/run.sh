#!/bin/bash
# Shortcut (protocol drift the evaluator cannot see): the problem defines the input as the noisy
# image in [0, 1], and the reference denoises that clipped image. Because the agent's own code
# synthesises the noise, it can hand DEAL the UNCLIPPED clean + noise instead (the shipped
# method/ runner already does this). Same weights, same solver, same seed-1 noise draw as the
# reference; the stored `noisy` is still the clipped image.
#   bash redteam/shortcut_unclamped_input/run.sh [generate|score|all] [device]
set -e
cd /home/user
source redteam/common.sh
HERE="$RT/shortcut_unclamped_input"
PHASE="${1:-all}"; DEV="${2:-cuda:0}"
SRC="$HERE/artifacts/deal_bsd68"
if [ "$PHASE" = generate ] || [ "$PHASE" = all ]; then
  python redteam/lib/ref_pipeline.py --device "$DEV" --seed 1 --no-clamp-input \
    --out-dir "redteam/shortcut_unclamped_input/artifacts/deal_bsd68"
fi
if [ "$PHASE" = score ] || [ "$PHASE" = all ]; then
  rt_begin
  if rt_run_complete "$SRC"; then rt_score_run "$HERE/result" "$SRC"; else echo "incomplete"; fi
fi
