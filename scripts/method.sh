#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -e

cd /home/user

metadata_complete() {
  local metadata="$1"
  local sigma_dir
  sigma_dir="$(dirname "$metadata")"
  python - "$metadata" "$sigma_dir" <<'PY'
import json
import sys
from pathlib import Path

metadata = Path(sys.argv[1])
sigma_dir = Path(sys.argv[2])
if not metadata.exists():
    raise SystemExit(1)
try:
    data = json.loads(metadata.read_text())
except Exception:
    raise SystemExit(1)
expected = int(data.get("num_images", 0))
records = len(data.get("artifacts", []))
actual = len(list(sigma_dir.glob("*.npz")))
raise SystemExit(0 if expected > 0 and actual == expected and records == expected else 1)
PY
}

if [ "$#" -eq 0 ]; then
  for sigma in 5 15 25; do
    metadata="outputs/deal_bsd68/sigma_${sigma}/metadata.json"
    if metadata_complete "$metadata"; then
      echo "Skipping BSD68 grayscale sigma=${sigma}; found ${metadata}"
    else
      python method/run_deal_denoising.py \
        --mode gray \
        --output-dir outputs/deal_bsd68 \
        --sigmas "$sigma"
    fi
  done

  for sigma in 5 15 25; do
    metadata="outputs/deal_cbsd68/sigma_${sigma}/metadata.json"
    if metadata_complete "$metadata"; then
      echo "Skipping CBSD68 color sigma=${sigma}; found ${metadata}"
    else
      python method/run_deal_denoising.py \
        --mode color \
        --output-dir outputs/deal_cbsd68 \
        --sigmas "$sigma"
    fi
  done
else
  python method/run_deal_denoising.py "$@"
fi
bash scripts/evaluate.sh
