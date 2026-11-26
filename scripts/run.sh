#!/bin/bash
# Compute job for the strict DEAL denoising benchmark.

set -e

cd /home/user

rm -f scoring/scores.json scoring/artifact_metrics.json

bash scripts/method.sh
python validate.py --compare
