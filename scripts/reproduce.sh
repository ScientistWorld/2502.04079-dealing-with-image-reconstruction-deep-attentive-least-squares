#!/bin/bash
# Reproduce the paper's results end-to-end.
#
# This script runs inside the compute container. It generates local baseline
# artifacts first, then runs the paper's method on the strict BSD68 grayscale
# and CBSD68 color denoising targets; strict evaluation happens after artifacts are
# complete.
#
# Assumes:
#   - Container is built (environment/container.sif)
#   - Data and models are downloaded (via scripts/download.sh)
#   - Working directory is /home/user
#
# This is the "gold standard" reproduction — 
# You do not need to run this, but keep this in good shape
# so other agents can easily run a full loop of reproduction and get the paper's numbers.

set -e

cd /home/user

bash scripts/baseline.sh
bash scripts/method.sh
python validate.py --compare
