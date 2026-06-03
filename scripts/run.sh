#!/bin/bash
# Compute job for the strict DEAL BSD68 grayscale core benchmark.

set -e

cd /home/user

rm -f scoring/scores.json scoring/artifact_metrics.json

bash scripts/evaluate.sh
python validate.py --compare
