# Targets

## Primary Target

Maximize average PSNR on the paper's Table 1 BSD68 grayscale denoising benchmark at AWGN noise levels 5, 15, and 25.

## Constraint Targets

Keep model size small, reported as `param_count_M`. Iteration counts and local sanity baselines are written to `scoring/artifact_metrics.json` as diagnostics, but the strict score target follows the paper's denoising table: PSNR under a compact model-size constraint.

## Experiments

Every experiment in `scoring/reference.json` corresponds to one denoising benchmark and noise level:

- `denoising_bsd68_gray_sigma_5`
- `denoising_bsd68_gray_sigma_15`
- `denoising_bsd68_gray_sigma_25`

CBSD68 color denoising is a natural `core_claim_plus` extension, but it is not part of the strict core score contract.
