#!/bin/bash
# Evaluate the held-out test slice from saved method artifacts.

set -e

cd /home/user

mkdir -p scoring

python eval/test/evaluate.py \
  --scores scoring/scores_test.json \
  --details scoring/artifact_metrics_test.json \
  "$@"
