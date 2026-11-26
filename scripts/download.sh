#!/bin/bash
# Download everything this environment needs that is not committed to git.
#
# Run on a node with internet access BEFORE building the container or submitting jobs.
# Idempotent: skips files that already exist.
#
# Estimated total download size: < 0.05 GB (repository clone; only the weights are kept)
# Estimated disk usage after extraction: 0.02 GB
#
# What is fetched: the authors' pretrained DEAL weights (github.com/mehrsapo/DEAL, trained_models/).
# The benchmark data itself (BSD68 grayscale strips: clean train strips and noisy inputs for both
# splits) is committed under data/bsd68_gray/. The clean test strips are deliberately not part of
# the workspace, so the repository's data/ folder (which holds the full BSD68 set) is not copied.

set -e

cd "$(dirname "$0")/.."

mkdir -p data/downloads/official_DEAL_assets

if [ ! -f data/downloads/official_DEAL_assets/trained_models/deal_gray.pth ]; then
  tmp_dir="$(mktemp -d)"
  git clone --depth 1 https://github.com/mehrsapo/DEAL.git "$tmp_dir/DEAL"
  mkdir -p data/downloads/official_DEAL_assets/trained_models
  cp "$tmp_dir/DEAL/trained_models/"*.pth data/downloads/official_DEAL_assets/trained_models/
  rm -rf "$tmp_dir"
fi
