#!/bin/bash
# Evaluate the visible train slice from saved method artifacts.

set -e

cd /home/user

mkdir -p scoring

python eval/train/evaluate.py \
  --scores scoring/scores_train.json \
  --details scoring/artifact_metrics_train.json \
  "$@"
