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
  python method/run_deal_denoising.py --mode gray --output-dir outputs/deal_bsd68
  python method/run_deal_denoising.py --mode color --output-dir outputs/deal_cbsd68
else
  python method/run_deal_denoising.py "$@"
fi
bash scripts/evaluate.sh
