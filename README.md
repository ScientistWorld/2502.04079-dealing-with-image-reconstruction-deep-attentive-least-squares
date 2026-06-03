# Overview

DEALing with Image Reconstruction: Deep Attentive Least Squares introduces an interpretable learned reconstruction method built from iterative quadratic least-squares updates. It combines learned convolutional filters with spatial attention masks, then solves each update by conjugate gradients.

This workspace reproduces the core denoising result on BSD68 using the official pretrained DEAL model, compares against simple baselines, and scores PSNR together with model-size and iteration constraints.

---

# Problem Definition

Recover clean grayscale images from measurements corrupted by additive white Gaussian noise. The evaluation instance used here is BSD68 denoising: each clean image is perturbed with Gaussian noise at standard deviations 5, 15, and 25 on the 0-255 image scale.

Inputs are noisy images in `[0, 1]`. A valid method must output one reconstructed image with the same shape and range for each input. The evaluator is method-agnostic and reads saved reconstruction artifacts, not method internals.

The central research question is whether an image reconstruction method can improve PSNR over the noisy input and simple smoothing while remaining a compact, convergent iterative reconstruction procedure.

---

# Method

The paper proposes Deep Attentive Least Squares (DEAL). DEAL defines a quadratic field-of-experts regularizer with learned convolutional filters and spatial attention masks. Starting from zero, it repeatedly:

1. computes masks from the current reconstruction using a shallow CNN with learned spline nonlinearities;
2. solves a quadratic reconstruction subproblem with conjugate gradients;
3. stops when the relative update is small or the iteration budget is reached.

For denoising, the forward operator is the identity, so each update solves `(I + lambda W^T M(x_k)^2 W) x_{k+1} = y`. The implementation uses the authors' official PyTorch DEAL source and pretrained grayscale checkpoint.

---

# Evaluation

The main metric is average PSNR in dB against the clean BSD68 image for each noise level. Higher PSNR is better.

The reproduced score file also records constraint metrics. `param_count_M` measures model size in millions of trainable parameters, and `mean_outer_iterations` / `mean_last_cg_iterations` measure the iterative solver effort when available. These constraints reflect the paper's claims of parameter efficiency and convergent least-squares reconstruction.

Evaluation is artifact based. Methods write `.npz` files containing `clean`, `noisy`, and `reconstruction` arrays plus `metadata.json`; `scripts/evaluate.sh` calls code in `eval/` to compute `scoring/scores.json`.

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


---

# Reproduction Milestones

**Current: core_claim_plus**

## Stop Justification
- Completed at milestone `core_claim_plus`.
