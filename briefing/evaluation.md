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
