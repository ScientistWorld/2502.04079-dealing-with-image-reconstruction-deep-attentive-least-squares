#!/bin/bash
# Classical baselines (noisy identity, Gaussian smoothing, TV denoising), tuned per noise level on
# train: writes outputs/<baseline>/{train,test}/<strip_id>.npy.

set -e

cd "$(dirname "$0")/.."

python baseline/run_baselines.py "$@"
