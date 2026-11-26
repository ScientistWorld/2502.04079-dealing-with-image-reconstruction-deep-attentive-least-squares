#!/bin/bash
# Run the paper's method (DEAL, authors' code and pretrained grayscale model) on the train and
# test inputs: writes outputs/deal/{train,test}/<strip_id>.npy and outputs/deal/model/.
# Resumable: strips with an existing output are skipped.
#
# Usage: bash scripts/method.sh [extra args for method/run_deal_denoising.py]

set -e

cd "$(dirname "$0")/.."

python method/run_deal_denoising.py "$@"
