#!/bin/bash
# Compute job for the DEAL reproduction.

set -e

cd /home/user

test -e data/downloads/official_DEAL_assets/data/test.h5
test -e data/downloads/official_DEAL_assets/trained_models/deal_gray.pth

mkdir -p outputs scoring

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

for sigma in 5 15 25; do
  metadata="outputs/deal_bsd68/sigma_${sigma}/metadata.json"
  if metadata_complete "$metadata"; then
    echo "Skipping BSD68 grayscale sigma=${sigma}; found ${metadata}"
  else
    python method/run_deal_denoising.py \
      --mode gray \
      --output-dir outputs/deal_bsd68 \
      --weights data/downloads/official_DEAL_assets/trained_models/deal_gray.pth \
      --sigmas "$sigma"
    if ! metadata_complete "$metadata"; then
      echo "BSD68 grayscale sigma=${sigma} did not finish cleanly."
      exit 1
    fi
    echo "Completed one missing DEAL sigma; exiting staged run before evaluation."
    exit 0
  fi
done

python baseline/run_baselines.py

rm -f scoring/scores.json scoring/artifact_metrics.json
python eval/evaluate_outputs.py
python validate.py --compare
