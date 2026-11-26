#!/bin/bash
# Hidden test evaluation: scores every method under outputs/ (plus any method named in
# scoring/scores_train.json) on the held-out test strips. No arguments needed.
# Writes scoring/scores_test.json (scored metrics) and scoring/artifact_metrics_test.json.
# A stale score file is removed first, so a crash can never leave an old or forged file behind.

set -u

cd "$(dirname "$0")/.."

mkdir -p scoring
rm -f scoring/scores_test.json scoring/artifact_metrics_test.json

python eval/test/evaluate.py \
  --scores scoring/scores_test.json \
  --details scoring/artifact_metrics_test.json \
  "$@"
rc=$?
if [ ! -s scoring/scores_test.json ]; then
  echo "{\"slice\": \"test\", \"_status\": \"evaluator failed (rc=$rc)\", \"experiments\": {}}" > scoring/scores_test.json
fi
exit $rc
