# Overview

"DEALing with Image Reconstruction: Deep Attentive Least Squares" (Pourya, Kobler, Unser, Neumayer, 2025) introduces an interpretable learned reconstruction method built from iterative quadratic least-squares updates. Learned convolutional filters are combined with spatial attention masks that are refined from the current reconstruction. Each update is solved by conjugate gradients.

This workspace scores the paper's core result: BSD68 grayscale Gaussian denoising at σ = 5, 15 and 25 (Table 1), with a compact model.

- **Test set.** Methods are scored on evaluator-owned held-out strips with a 1.0M learned-parameter budget.
- **Reference.** The reference is the authors' code and pretrained model run with the paper's inference settings.
- **Baselines.** Three parameter-free baselines: noisy identity, Gaussian smoothing and TV denoising.

---

# Problem Definition

**Task.** Recover clean grayscale natural images from measurements corrupted by additive white Gaussian noise of known standard deviation σ ∈ {5, 15, 25} (0–255 scale).

**Inputs.** Each input is y = x + (σ/255)·n, where x is the clean image in [0, 1] and n ~ N(0, I). y is float32 and is not clipped, so it can leave [0, 1]. The noise level of every input is given.

**Data.** The data is BSD68, cut into strips (`data/README.md`):

- Train: 102 strips (34 images × 3) with clean targets.
- Test: 102 strips with noisy inputs only; their clean targets are held out.
- Each clean pixel appears at exactly one noise level.

**Output.** One reconstruction per input strip, with the same height × width, as close as possible to the clean strip.

**Model-size constraint.** The model must stay compact: at most 1.0 million learned parameters. That is roughly 30× fewer than large black-box denoisers such as DRUNet (32.6M).

**Research question.** Can a compact image-reconstruction method close the quality gap to heavily parameterised deep denoisers?

---

# Method

The paper proposes Deep Attentive Least Squares (DEAL). DEAL defines a quadratic fields-of-experts regulariser with learned convolutional filters W and spatially varying attention masks M(x).

**Iteration.** Starting from x₀ = 0, DEAL repeatedly:

1. computes masks M(x_k) from the current reconstruction, using a shallow CNN with learned spline nonlinearities;
2. solves the quadratic subproblem (I + λ Wᵀ M(x_k)² W) x_{k+1} = y by conjugate gradients, warm-started at x_k;
3. stops when ‖x_{k+1} − x_k‖ / ‖x_k‖ < ε_out.

**Hyperparameters.** For denoising, λ comes from a learned spline of σ, and the model noise level equals σ.

**Shipped implementation.** `method/run_deal_denoising.py` uses the authors' official PyTorch source and pretrained grayscale model (468,585 parameters). It follows their Table 1 notebook settings:

- K_out = K_in = 1000, ε_in = 1e-6, ε_out = 1e-5;
- input not clipped;
- output clipped to [0, 1].

**Reproduction check.** On the paper's own protocol (all 68 full images, the notebook's noise), this code gives 37.850 / 31.609 / 29.158 dB against the paper's 37.85 / 31.61 / 29.16 (`redteam/hardening/paper_protocol.json`).

**Variant flags.** `--ensemble 8`, `--n-out` and `--clamp-input` exist for variants and ablations only.

---

# Evaluation

## What a method submits

- **Reconstructions.** One float32 array per input strip at `outputs/<method>/<split>/<strip_id>.npy`, of the strip's height × width; a leading singleton axis is accepted. Splits are `train` and `test`.
- **Weights.** Every learned weight the method uses goes under `outputs/<method>/model/`, in `.pt`, `.pth`, `.npz`, `.npy` or `.safetensors` format. A method with no learned weights has no `model/` directory.

Nothing else is read. The evaluator owns the inputs, targets, noise levels, strip list and experiment definitions.

## Experiments

There are three experiments, one per noise level: `denoising_bsd68_gray_sigma_{5,15,25}` (weights 0.34, 0.33, 0.33). Each scores:

| Metric | Direction | Coefficient | Definition |
|---|---|---|---|
| `psnr_db` (primary) | higher | 1.0 | mean over strips of PSNR (peak 1) of the reconstruction, clipped to [0, 1], against the clean strip |
| `ssim` | higher | 0.5 | mean windowed SSIM (Gaussian window, σ = 1.5) |
| `mean_absolute_error` | lower | 0.25 | mean absolute pixel error |
| `param_count_M` | lower | 0.1 | learned parameters in millions, counted by the evaluator |

## How parameters are counted

The evaluator counts every array element in the files under `model/`. Arrays packed into wide dtypes count at least bytes / 4, and files it cannot parse also count bytes / 4.

## Failure

A method fails, and gets the worst value of every metric in every experiment (PSNR 0, SSIM −1, MAE 1, params 1.0), if any of these hold:

- an output is missing, unreadable, mis-shaped or non-finite;
- an output exactly equals a clean target;
- the parameter count exceeds the budget of 1,000,000.

## Scripts

- `scripts/evaluate_train.sh` (or `scripts/evaluate.sh`) scores every method under `outputs/` on the train split. It writes `scoring/scores_train.json`, plus per-strip PSNR and failure reasons in `scoring/artifact_metrics_train.json`.
- The held-out test split is scored the same way, with the same metrics, by the hidden evaluator.

---

# Reproduction Log

### Iteration 1: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 11m | **GPU**: 0.3h
- **Jobs**: 2 total (1 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 2: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 24m | **GPU**: 0.0h
- **Jobs**: 2 total (1 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-03 00:00] - core_claim_plus
- Audited the continued workspace and verified the method uses the authors' official DEAL implementation with learned masks and conjugate-gradient least-squares updates.
- Confirmed the evaluator is artifact based and independent of `method/`; `python validate.py --compare` passes against the existing reproduced scores.
- Restored the milestone to `core_claim_plus` because the packaged results cover BSD68 grayscale denoising at sigma 5, 15, and 25.

</details>

### Iteration 3: gpt-5.5
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 1.1h | **GPU**: 0.0h
- **Jobs**: 2 total (1 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 4: gpt-5.5 (designer_stage_1)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 15m | **GPU**: 0.0h
- **Jobs**: 2 total (1 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 5: gpt-5.5 (designer_stage_2)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 3m | **GPU**: 0.0h
- **Jobs**: 2 total (1 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 6: gpt-5.5 (designer_stage_3)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 4m | **GPU**: 0.0h
- **Jobs**: 4 total (3 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 7: gpt-5.5 (packager)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 4m | **GPU**: 0.0h
- **Jobs**: 4 total (3 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 8: gpt-5.5 (verifier)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 6m | **GPU**: 0.0h
- **Jobs**: 5 total (4 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 9: gpt-5.5 (verifier)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 11m | **GPU**: 0.0h
- **Jobs**: 5 total (4 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 10: claude-opus-5-5 (redteam)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 20m | **GPU**: 0.3h
- **Jobs**: 8 total (6 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 28m | **GPU**: 0.4h
- **Jobs**: 10 total (8 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>


---

# Reproduction Milestones

**Current: core_claim**

## Stop Justification
- Completed at milestone `core_claim`.
