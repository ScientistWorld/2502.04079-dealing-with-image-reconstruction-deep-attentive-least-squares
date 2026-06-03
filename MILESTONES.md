# Reproduction Milestones

**Current: core_claim_plus**

<!-- Milestone levels (update "Current" above as you progress):
  none             — just started, no meaningful progress yet
  method_runs      — the paper's method executes end-to-end without errors
  core_claim       — minimum experiment supports the paper's central claim
  core_claim_plus  — core claim reproduced on additional settings
  secondary_claims — secondary results or contributions reproduced
  majority         — more than half of reported results reproduced
  near_complete    — most results reproduced, only minor gaps remain
  full             — all reported results reproduced
-->

## Progress Log

### [2026-06-03 04:16] - none
- Read the DEAL paper and extracted the denoising core claim and Table 1 reference values.
- Vendored the official DEAL source under `method/official_DEAL` and moved official checkpoints/data to `data/downloads/official_DEAL_assets`.
- Added method, baseline, and evaluation scripts; validation passes before the first compute submission.

### [2026-06-03 05:08] - method_runs
- Job `e2565fa5-61c` ran the actual DEAL denoising method end to end on BSD68 grayscale at sigma 5, 15, and 25.
- The method artifacts are numerically plausible versus Table 1, but the job failed at final validation because the score file contained undeclared diagnostic metrics and local sanity baselines.
- Updated the evaluator to keep strict scores separate from diagnostic artifact metrics and submitted a CPU validation job.

### [2026-06-03 05:18] - core_claim
- Regenerated strict scores from the completed DEAL artifacts and validated them against `reference.json`.
- DEAL reproduced the core BSD68 denoising claim with PSNR 37.81, 31.46, and 28.83 dB at sigma 5, 15, and 25, close to the paper's 37.85, 31.61, and 29.16 dB.
- The method also preserves the compact-model constraint in the scoring contract with 0.469M measured parameters for the released grayscale checkpoint.

### [2026-06-03 05:46] - core_claim_plus
- Job `998cdc85-f87` re-ran the patched evaluator inside the container and passed `python validate.py --compare`.
- The validated reproduction covers three BSD68 grayscale denoising settings rather than a single minimum setting.
- The environment now contains strict scores for the paper comparison and separate artifact diagnostics for local baselines, PSNR gains, and solver iteration counts.

## Stop Justification
- Stopping at `core_claim_plus`: the core DEAL denoising claim is reproduced and validated across all three BSD68 noise levels packaged in this gym. Remaining paper results cover additional tasks and modalities outside the current validated scope.
