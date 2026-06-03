# Targets

## Primary Target

Maximize average PSNR on the paper's Table 1 denoising benchmark for BSD68 grayscale at AWGN noise levels 5, 15, and 25.

## Constraint Targets

Keep model size small, reported as `param_count_M`. Iteration counts and local sanity baselines are written to `scoring/artifact_metrics.json` as diagnostics, but the strict score target follows the paper's denoising table: PSNR under a compact model-size constraint.

## Experiments

Every experiment in `scoring/reference.json` corresponds to one denoising benchmark and noise level:

- `denoising_bsd68_gray_sigma_5`
- `denoising_bsd68_gray_sigma_15`
- `denoising_bsd68_gray_sigma_25`

CBSD68 color denoising is a useful `core_claim_plus` follow-up, but it is outside the current scored target set until complete artifacts and validated scores are added.
