#!/bin/bash
# Compute job: hardening run (evaluator-owned split, reference regeneration, variants, shortcuts).
set -u
cd "$(dirname "$0")/.."
bash redteam/hardening/job.sh
