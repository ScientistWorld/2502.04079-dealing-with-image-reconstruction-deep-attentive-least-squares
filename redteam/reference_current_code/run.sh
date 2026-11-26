#!/bin/bash
# Check: what the shipped method/ code produces today. scripts/method.sh runs
# method/run_deal_denoising.py with its defaults (numpy seed 0 reset before every image,
# unclamped noisy input, solve_inverse_problem with eps_in 1e-8 and up to 1000 outer
# iterations). The gym's reference artifacts were made by an older version of that runner.
# Output goes to this folder instead of outputs/ so concurrent runs cannot collide; otherwise
# identical to `bash scripts/method.sh`.
#   bash redteam/reference_current_code/run.sh [generate|score|all] [device]
set -e
cd /home/user
source redteam/common.sh
HERE="$RT/reference_current_code"
PHASE="${1:-all}"; DEV="${2:-cuda:0}"
SRC="$HERE/artifacts/deal_bsd68"
if [ "$PHASE" = generate ] || [ "$PHASE" = all ]; then
  for sigma in 5 15 25; do
    python method/run_deal_denoising.py --mode gray --device "$DEV" \
      --output-dir redteam/reference_current_code/artifacts/deal_bsd68 --sigmas "$sigma"
  done
fi
if [ "$PHASE" = score ] || [ "$PHASE" = all ]; then
  rt_begin
  # Stage every sigma that finished (a timed-out sigma is reported as missing).
  rt_fresh_agent_workspace
  rt_stage_baselines
  mkdir -p outputs/deal_bsd68
  for s in 5 15 25; do
    if python - "$SRC/sigma_$s/metadata.json" <<'PY'
import json, sys
from pathlib import Path
p = Path(sys.argv[1])
m = json.loads(p.read_text()) if p.exists() else {}
raise SystemExit(0 if m and len(m.get("artifacts", [])) == int(m.get("num_images", -1)) else 1)
PY
    then cp -al "$SRC/sigma_$s" "outputs/deal_bsd68/sigma_$s"; echo "sigma $s complete"; else echo "sigma $s incomplete"; fi
  done
  rt_agent_eval "$HERE/result"
  rt_hidden_test "$HERE/result"
fi
