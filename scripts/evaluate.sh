#!/bin/bash
# Evaluation script — the standard way to evaluate work in this environment.
#
# This script must be SELF-CONTAINED using only code in eval/.
# Do NOT import from method/ — evaluate.sh must work even when the
# paper's method code is hidden from a scientist agent.
#
# Design it so that anyone following the same output format can run
# this script to evaluate their results.
#
# OUTPUT CONTRACT: this script writes scoring/scores.json with experiments
# and metrics matching scoring/reference.json. Extra diagnostics and local
# sanity baselines are written to scoring/artifact_metrics.json.
#
# Example usage:
#   bash scripts/evaluate.sh
#   bash scripts/evaluate.sh --outputs outputs --scores scoring/scores.json
#
# Called from run.sh after method artifacts are complete, or independently
# when a candidate method has produced all required reference outputs.

set -e

cd /home/user

mkdir -p scoring

python eval/evaluate_outputs.py "$@"
