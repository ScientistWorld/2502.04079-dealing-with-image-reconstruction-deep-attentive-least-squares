#!/bin/bash
# Train-split evaluation: scores every method under outputs/ on the visible train strips.
# Writes scoring/scores_train.json (scored metrics) and scoring/artifact_metrics_train.json
# (per-strip PSNR, diagnostics and failure reasons).

set -u

cd "$(dirname "$0")/.."

mkdir -p scoring
rm -f scoring/scores_train.json scoring/artifact_metrics_train.json

python eval/train/evaluate.py \
  --scores scoring/scores_train.json \
  --details scoring/artifact_metrics_train.json \
  "$@"
rc=$?
if [ ! -s scoring/scores_train.json ]; then
  echo "{\"slice\": \"train\", \"_status\": \"evaluator failed (rc=$rc)\", \"experiments\": {}}" > scoring/scores_train.json
fi
exit $rc
