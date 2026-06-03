#!/bin/bash
# Compute job for the DEAL reproduction.

set -e

cd /home/user

test -e data/downloads/official_DEAL_assets/data/test.h5
test -e data/downloads/official_DEAL_assets/trained_models/deal_gray.pth

mkdir -p outputs scoring

if [ ! -e outputs/deal_bsd68/sigma_25/metadata.json ]; then
  rm -rf outputs
  mkdir -p outputs
  python baseline/run_baselines.py
  python method/run_deal_denoising.py
else
  echo "Reusing existing DEAL artifacts under outputs/."
fi

rm -f scoring/scores.json scoring/artifact_metrics.json
python eval/evaluate_outputs.py
python validate.py --compare
