#!/bin/bash
# Compute job: reproduce the gym's reference end to end (GPU recommended): baselines, DEAL on the
# train and test inputs (resumable), train and hidden-test evaluation, and validation.
# The hardening evidence is produced by redteam/hardening/job.sh (see HARDENING.md).
set -u
cd "$(dirname "$0")/.."
bash scripts/reproduce.sh
