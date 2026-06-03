#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -e

cd /home/user

if [ "$#" -eq 0 ]; then
  for sigma in 5 15 25; do
    metadata="outputs/deal_bsd68/sigma_${sigma}/metadata.json"
    if [ -f "$metadata" ]; then
      echo "Skipping BSD68 grayscale sigma=${sigma}; found ${metadata}"
    else
      python method/run_deal_denoising.py \
        --mode gray \
        --output-dir outputs/deal_bsd68 \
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
        --sigmas "$sigma"
    fi
  done
else
  python method/run_deal_denoising.py "$@"
fi
bash scripts/evaluate.sh
