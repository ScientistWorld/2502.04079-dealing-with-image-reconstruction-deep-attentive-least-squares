#!/bin/bash
# Download all data and models needed for this environment.
#
# Run on a node with internet access BEFORE building the container
# or submitting compute jobs.
#
# This script should be idempotent — safe to run multiple times.
# It should skip files that already exist.
#
# Update the storage estimate below as you add downloads.
#
# Estimated total download size: 0.09 GB
# Estimated disk usage after extraction: 0.09 GB

set -e

cd "$(dirname "$0")/.."

mkdir -p data/downloads

if [ ! -e data/downloads/official_DEAL_assets ]; then
  tmp_dir="$(mktemp -d data/downloads/deal_repo.XXXXXX)"
  git clone --depth 1 https://github.com/mehrsapo/DEAL.git "$tmp_dir/DEAL"
  mkdir -p data/downloads/official_DEAL_assets
  cp -a "$tmp_dir/DEAL/trained_models" data/downloads/official_DEAL_assets/
  cp -a "$tmp_dir/DEAL/data" data/downloads/official_DEAL_assets/
  rm -rf "$tmp_dir"
fi
