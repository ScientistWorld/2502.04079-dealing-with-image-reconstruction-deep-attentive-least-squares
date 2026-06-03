# Targets

## Primary Target

Maximize average PSNR on the paper's Table 1 denoising benchmarks: BSD68 grayscale and CBSD68 color at AWGN noise levels 5, 15, and 25.

## Constraint Targets

Keep model size small, reported as `param_count_M`. Iteration counts and local sanity baselines are written to `scoring/artifact_metrics.json` as diagnostics, but the strict score target follows the paper's denoising table: PSNR under a compact model-size constraint.

## Experiments

Every experiment in `scoring/reference.json` corresponds to one denoising benchmark and noise level:

- `denoising_bsd68_gray_sigma_5`
- `denoising_bsd68_gray_sigma_15`
- `denoising_bsd68_gray_sigma_25`
- `denoising_cbsd68_color_sigma_5`
- `denoising_cbsd68_color_sigma_15`
- `denoising_cbsd68_color_sigma_25`
