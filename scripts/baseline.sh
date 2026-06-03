#!/bin/bash
# Generate lightweight local baseline artifacts.
#
# Usage:
#   bash scripts/baseline.sh

set -e

cd /home/user

python baseline/run_baselines.py "$@"
