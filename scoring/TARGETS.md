# Targets

## Primary Target

Maximize average PSNR on BSD68 grayscale denoising at noise levels 5, 15, and 25.

## Constraint Targets

Keep model size small, reported as `param_count_M`. For DEAL, also keep the iterative reconstruction behavior measurable through `mean_outer_iterations` and `mean_last_cg_iterations`.

## Experiments

Every experiment in `scoring/reference.json` and `scoring/scores.json` corresponds to one BSD68 noise level:

- `denoising_bsd68_gray_sigma_5`
- `denoising_bsd68_gray_sigma_15`
- `denoising_bsd68_gray_sigma_25`
