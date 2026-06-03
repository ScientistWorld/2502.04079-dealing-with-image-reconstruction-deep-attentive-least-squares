# Targets

## Primary Target

Maximize average PSNR on BSD68 grayscale denoising at noise levels 5, 15, and 25.

## Constraint Targets

Keep model size small, reported as `param_count_M`. Iteration counts and local sanity baselines are written to `scoring/artifact_metrics.json` as diagnostics, but the strict score target follows the paper's reported BSD68 table: PSNR under a compact model-size constraint.

## Experiments

Every experiment in `scoring/reference.json` and `scoring/scores.json` corresponds to one BSD68 noise level:

- `denoising_bsd68_gray_sigma_5`
- `denoising_bsd68_gray_sigma_15`
- `denoising_bsd68_gray_sigma_25`
