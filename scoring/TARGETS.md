# Targets

## Primary target

Maximise mean PSNR on the held-out BSD68 grayscale strips at σ = 5, 15 and 25. This is the paper's Table 1 denoising benchmark, on the gym's strip protocol.

## Constraint targets

- **Compact model.** At most 1,000,000 learned parameters, counted by the evaluator from `outputs/<method>/model/`; above that the run fails. Within the budget, fewer parameters score slightly better (`param_count_M`, coefficient 0.1).
- **Valid outputs.** One finite reconstruction of the right shape for every strip.

## Secondary quality targets

SSIM (structural fidelity) and mean absolute error, scored in every experiment.

## Experiments (each corresponds to an entry in `scoring/scores_test.json`)

- `denoising_bsd68_gray_sigma_5`
- `denoising_bsd68_gray_sigma_15`
- `denoising_bsd68_gray_sigma_25`

## Reference points

| | test PSNR σ5 / σ15 / σ25 (dB) |
|---|---|
| reference | 38.094 / 31.565 / 29.265 |
| TV denoising | 36.633 / 29.969 / 27.560 |
| noisy input | 34.254 / 24.742 / 20.412 |

Large black-box denoisers reach about +0.2 dB over the reference but exceed the parameter budget.

## Not scored

The paper's colour denoising, super-resolution, deblurring and MRI experiments are not scored.
