#!/bin/bash
# Compute job for the DEAL reproduction.

set -e

cd /home/user

test -e data/downloads/official_DEAL_assets/data/test.h5
test -e data/downloads/official_DEAL_assets/trained_models/deal_gray.pth

rm -rf outputs scoring/scores.json
mkdir -p outputs scoring

python baseline/run_baselines.py
python method/run_deal_denoising.py
python eval/evaluate_outputs.py
python validate.py --compare
