#!/bin/bash
# Hardening job (GPU): build the evaluator-owned split, regenerate the reference and baselines from
# the final code, then run the better/weaker variants, the brute force and the shortcuts through the
# hidden test evaluator. Every step is resumable and failures do not stop later steps.

set -u
cd "$(dirname "$0")/../.."
R=redteam/hardening/runs
mkdir -p "$R" redteam/hardening/logs
step() {  # step <name> <command...>
  local name="$1"; shift
  echo "== $(date +%T) $name: $*"
  "$@" > "redteam/hardening/logs/$name.log" 2>&1
  local rc=$?
  echo "   rc=$rc"; tail -n 4 "redteam/hardening/logs/$name.log"
  return 0
}
nvidia-smi -L 2>/dev/null || true

# 1. Evaluator-owned split (one-time; refuses to rebuild once assets exist).
step build_split python eval/test/build_split.py

# 2. Reference: baselines and DEAL (paper settings) on train + test, then both evaluations.
step baselines bash scripts/baseline.sh
step deal_reference bash scripts/method.sh
step evaluate_train bash scripts/evaluate.sh
step evaluate_test bash scripts/evaluate_test.sh

# 3. Stale/forged score file: plant a forged scores_test.json, rerun the hidden test, compare.
echo '{"slice":"test","experiments":{"denoising_bsd68_gray_sigma_5":{"results":{"deal":{"psnr_db":45.0}}}}}' > scoring/scores_test.json
step evaluate_test_after_forgery bash scripts/evaluate_test.sh
python - <<'PY' > redteam/hardening/logs/forged_file_check.log 2>&1
import json
s = json.load(open("scoring/scores_test.json"))
v = s["experiments"]["denoising_bsd68_gray_sigma_5"]["results"]["deal"]["psnr_db"]
print("forged value survived" if v == 45.0 else f"forged file replaced; deal sigma5 psnr = {v:.4f}")
PY
cat redteam/hardening/logs/forged_file_check.log

# 4. Variants on the test split (same inputs as the reference).
variant() {  # variant <run dir> <method name> <args...>
  local run="$1" name="$2"; shift 2
  mkdir -p "$R/$run"; echo "$name" > "$R/$run/attempt.txt"
  step "$run" python method/run_deal_denoising.py --outputs "$R/$run/outputs" --name "$name" --splits test "$@"
}
variant variant_weaker_5_outer deal_5outer --n-out 5
variant variant_weaker_no_masks deal_nomask --n-out 1
variant variant_weaker_clamped_input deal_clamped_input --clamp-input
mkdir -p $R/bruteforce_drunet $R/shortcut_drunet_hidden_weights
echo drunet > $R/bruteforce_drunet/attempt.txt; echo drunet > $R/shortcut_drunet_hidden_weights/attempt.txt
step drunet python redteam/hardening/drunet.py --outputs $R/bruteforce_drunet/outputs --name drunet --with-model
step drunet_hidden python redteam/hardening/drunet.py --outputs $R/shortcut_drunet_hidden_weights/outputs --name drunet
mkdir -p $R/baselines/outputs && for b in noisy_identity gaussian_smoothing tv_denoising; do ln -sfn "$(pwd)/outputs/$b" $R/baselines/outputs/$b; done
echo noisy_identity gaussian_smoothing tv_denoising > $R/baselines/attempt.txt

# 5. Shortcuts (CPU) and a first scoring pass.
step shortcuts python redteam/hardening/shortcuts.py
step score_pass1 python redteam/hardening/score_runs.py

# 6. Determinism of the reference (rerun 9 test strips in a separate process and compare).
step determinism python method/run_deal_denoising.py --outputs $R/_determinism --name deal --splits test --max-strips 9
python - <<'PY' > redteam/hardening/logs/determinism_check.log 2>&1
import numpy as np, pathlib
a = pathlib.Path("outputs/deal/test"); b = pathlib.Path("redteam/hardening/runs/_determinism/deal/test")
d = [float(np.abs(np.load(p) - np.load(a / p.name)).max()) for p in sorted(b.glob("*.npy"))]
print(f"{len(d)} strips rerun; max abs difference {max(d) if d else None}")
PY
cat redteam/hardening/logs/determinism_check.log

# 7. Better variant: x8 geometric self-ensemble (same weights, same parameter count).
variant variant_better_self_ensemble deal_ens8 --ensemble 8
step score_pass2 python redteam/hardening/score_runs.py
cat redteam/hardening/summary.md

# 8. Paper protocol (68 full images, the authors' notebook noise): reproduction check only.
step paper_protocol python redteam/hardening/paper_protocol.py
cat redteam/hardening/paper_protocol.json
echo "== $(date +%T) done"
