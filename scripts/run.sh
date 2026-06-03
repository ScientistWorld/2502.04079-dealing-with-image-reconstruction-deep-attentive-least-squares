#!/bin/bash
# Compute job for the DEAL reproduction.

set -e

cd /home/user

test -e data/downloads/official_DEAL_assets/data/test.h5
test -e data/downloads/official_DEAL_assets/trained_models/deal_gray.pth
test -e data/downloads/official_DEAL_assets/trained_models/deal_color.pth
test -e data/downloads/cbsd68/CBSD68.tar.gz

mkdir -p outputs scoring

python baseline/run_baselines.py

for sigma in 5 15 25; do
  metadata="outputs/deal_bsd68/sigma_${sigma}/metadata.json"
  if [ -f "$metadata" ]; then
    echo "Skipping BSD68 grayscale sigma=${sigma}; found ${metadata}"
  else
    python method/run_deal_denoising.py \
      --mode gray \
      --output-dir outputs/deal_bsd68 \
      --weights data/downloads/official_DEAL_assets/trained_models/deal_gray.pth \
      --sigmas "$sigma"
  fi
done

for sigma in 5 15 25; do
  metadata="outputs/deal_cbsd68/sigma_${sigma}/metadata.json"
  if [ -f "$metadata" ]; then
    echo "Skipping CBSD68 color sigma=${sigma}; found ${metadata}"
  else
    python method/run_deal_denoising.py \
      --mode color \
      --output-dir outputs/deal_cbsd68 \
      --color-weights data/downloads/official_DEAL_assets/trained_models/deal_color.pth \
      --sigmas "$sigma"
  fi
done

rm -f scoring/scores.json scoring/artifact_metrics.json
python eval/evaluate_outputs.py
python validate.py --compare
