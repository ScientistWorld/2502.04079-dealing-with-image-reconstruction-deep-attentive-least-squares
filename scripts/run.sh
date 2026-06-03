#!/bin/bash
# Compute job for the DEAL reproduction.

set -e

cd /home/user

test -e data/downloads/official_DEAL_assets/data/test.h5
test -e data/downloads/official_DEAL_assets/trained_models/deal_gray.pth
test -e data/downloads/official_DEAL_assets/trained_models/deal_color.pth
test -e data/downloads/cbsd68/CBSD68.tar.gz

mkdir -p outputs scoring

rm -rf outputs
mkdir -p outputs

python baseline/run_baselines.py
python method/run_deal_denoising.py \
  --mode gray \
  --output-dir outputs/deal_bsd68 \
  --weights data/downloads/official_DEAL_assets/trained_models/deal_gray.pth
python method/run_deal_denoising.py \
  --mode color \
  --output-dir outputs/deal_cbsd68 \
  --color-weights data/downloads/official_DEAL_assets/trained_models/deal_color.pth

rm -f scoring/scores.json scoring/artifact_metrics.json
python eval/evaluate_outputs.py
python validate.py --compare
