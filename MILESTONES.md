# Reproduction Milestones

**Current: none**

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

## Stop Justification
- Not stopped. A compute job is being submitted to run the actual DEAL method and produce scores.
