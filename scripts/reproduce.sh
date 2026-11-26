#!/bin/bash
# Reproduce the gym's reference end to end (runs inside the compute container, GPU recommended):
# baselines, DEAL on train + test, train evaluation, and (when eval/test/ is present) the hidden
# test evaluation. Assumes scripts/download.sh has fetched the DEAL weights.

set -e

cd "$(dirname "$0")/.."

bash scripts/baseline.sh
bash scripts/method.sh
bash scripts/evaluate.sh
if [ -f eval/test/evaluate.py ]; then
  bash scripts/evaluate_test.sh
fi
python validate.py --compare
