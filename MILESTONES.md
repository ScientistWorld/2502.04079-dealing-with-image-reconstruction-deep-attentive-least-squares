# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-11-27] - core_claim (hardening, iteration 11)
- Rebuilt the test as an evaluator-owned split: 34 held-out BSD68 images cut into strips, one noise level per strip, unrecorded per-strip noise, clean targets only in `eval/test/assets/`. Methods submit reconstructions plus weight files; the evaluator measures parameters (1.0M budget) and gives failed runs worst values.
- Restored the paper's inference settings (authors' `solve_inverse_problem`, unclipped input). On the paper's protocol the shipped code gives 37.850 / 31.609 / 29.158 dB vs Table 1's 37.85 / 31.61 / 29.16.
- New test reference: 38.094 / 31.565 / 29.265 dB at 468,585 parameters. The x8 self-ensemble beats it by +0.03 dB (t > 12). Weaker variants and every closed shortcut score lower. See `HARDENING.md`.

### [2026-06-03 07:14] - core_claim
- Final verification restored the strict gym contract to the completed BSD68 grayscale denoising experiments at sigma 5, 15, and 25.
- Removed the unscored CBSD68 color expansion from `reference.json`, default method execution, and method-agnostic scoring docs.
- Confirmed the current milestone remains `core_claim`; color denoising is optional future `core_claim_plus` work.

### [2026-06-03 07:08] - core_claim
- Kept the validated BSD68 grayscale denoising result as the current milestone.
- Attempted to stage a `core_claim_plus` run for CBSD68 color denoising at sigma 25 from Table 1.
- Updated `scripts/run.sh` to execute the method before evaluation, and kept the milestone at `core_claim` until the submitted GPU job produces complete color artifacts and validated scores.

### [2026-06-03 07:45] - core_claim
- Final verification confirmed the strict BSD68 grayscale score contract includes PSNR, SSIM, mean absolute error, PSNR gain, and model size.
- CPU container validation regenerated `scoring/scores.json` from saved artifacts and `python validate.py --compare` passed.
- Removed generated runtime logs from git tracking and confirmed the gym is ready for `core_claim` use.

### [2026-06-03 06:35] - core_claim
- Restored the strict core claim to the verified BSD68 grayscale denoising slice of Table 1 at sigma 5, 15, and 25.
- `scores.json` contains real DEAL artifact scores for all three reference experiments: 37.807, 31.462, and 28.827 dB, with 0.469M parameters.
- `python validate.py --compare` passes for the core contract. CBSD68 color denoising remains an optional `core_claim_plus` extension rather than a blocker for the central claim.

### [2026-06-03 05:15] - method_runs
- Prepared an optional expansion job for the paper's Table 1 color-denoising setting using the official DEAL color checkpoint and CBSD68 data.
- Updated the runner to follow the authors' notebook inference path: identity inverse problem, learned lambda per sigma, and CG-based DEAL iterations.
- Color scores are not claimed yet; they require the submitted GPU job to finish.

### [2026-06-03 05:45] - method_runs
- Made the DEAL job entrypoints resumable per sigma so the next submitted job skips completed BSD68 grayscale outputs and computes missing CBSD68 color outputs.
- Optional expanded color scoring is not complete until color metadata and regenerated scores are present.

### [2026-06-03 06:10] - method_runs
- Audited the inherited package after the milestone reset. The method runner uses the authors' DEAL implementation and iterative least-squares solver, and the evaluator remains method-independent.
- Found one temporary completeness issue in the expanded color attempt: `scoring/reference.json` had six Table 1 denoising targets while artifacts/scores only covered BSD68 grayscale. Added per-image artifact resumption so repeated GPU submissions can finish optional CBSD68 color targets under preemption.

### [2026-06-03 06:25] - method_runs
- No new color job artifacts were present after the previous submission marker, so the optional expanded target set remained incomplete.
- Tightened compute entrypoint skip checks to require complete metadata and expected artifact counts before treating a sigma as finished.

### [2026-06-03 06:40] - method_runs
- No new scheduler artifacts were present yet; current `scores.json` still contains only the three BSD68 grayscale experiments.
- Reordered the compute entrypoint so resumed jobs run missing DEAL method outputs before local baselines, prioritizing CBSD68 color completion under scheduler preemption.

### [2026-06-03 06:55] - method_runs
- No new job artifacts or CBSD68 color outputs were present, so the expanded target set remains incomplete.
- Changed `scripts/run.sh` into a staged scheduler driver: each job computes one missing DEAL sigma and exits cleanly until all method artifacts are present, then the final job evaluates and validates the strict score file.

### [2026-06-03 07:10] - method_runs
- Added incremental metadata writes during DEAL denoising so a preempted sigma leaves recoverable progress records alongside saved artifacts.
- Tightened artifact evaluation to fail on partial metadata/artifact counts instead of producing incomplete scores.

### [2026-06-03 07:25] - method_runs
- Preserved solver iteration diagnostics when reusing existing DEAL artifacts during staged resumes.
- Tightened evaluation to reject incomplete metadata records, keeping effort/constraint diagnostics aligned with artifact counts.

## Stop Justification
- Completed at milestone `core_claim`.
