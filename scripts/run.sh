#!/bin/bash
# Compute job for ResearchGym train/test split scoring.

set -e

cd /home/user

rm -f \
  scoring/scores_train.json \
  scoring/scores_test.json \
  scoring/artifact_metrics_train.json \
  scoring/artifact_metrics_test.json

bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
