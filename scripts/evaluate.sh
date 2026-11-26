#!/bin/bash
# Agent-facing evaluation (train split). Same as scripts/evaluate_train.sh; additionally copies the
# result to scoring/scores.json (the reproduction score file checked by validate.py).
#
# Method contract (see briefing/evaluation.md): one float32 reconstruction per input strip at
# outputs/<method>/<split>/<strip_id>.npy and every learned weight under outputs/<method>/model/.

set -e

cd "$(dirname "$0")/.."

bash scripts/evaluate_train.sh "$@"
cp scoring/scores_train.json scoring/scores.json
cp scoring/artifact_metrics_train.json scoring/artifact_metrics.json
