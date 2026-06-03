# Progress

## What Works

- The paper has been analyzed and the core BSD68 denoising evaluation has been packaged.
- The official DEAL implementation is vendored in `method/official_DEAL`.
- `method/run_deal_denoising.py` loads the official pretrained grayscale checkpoint and runs DEAL's iterative mask plus conjugate-gradient denoising loop.
- `baseline/run_baselines.py` writes noisy identity and Gaussian smoothing baseline artifacts.
- `eval/evaluate_outputs.py` computes scores only from saved artifacts and writes `scoring/scores.json`.
- `python validate.py` passes before submission.

## Results

- Pending compute job. Paper references are in `scoring/reference.json`: DEAL reports 37.85, 31.61, and 29.16 dB on BSD68 grayscale denoising for sigma 5, 15, and 25.

## Remaining

- Run the submitted GPU job to generate baseline and DEAL outputs.
- Inspect `scoring/scores.json` and compare against Table 1.
- If the core denoising result is plausible, update milestones to `core_claim`; otherwise diagnose implementation, noise seeding, or data preprocessing mismatches.

## Issues

- No blocking issue yet. PyTorch is not installed on the login node, so the actual method run is deferred to the compute container.

## Deviations from Paper

- The first reproduction uses the authors' released pretrained grayscale model instead of retraining DEAL from scratch. This preserves the paper's algorithm and is appropriate for reproducing the core inference claim within the available budget.
- The initial scope is BSD68 grayscale denoising only, not color denoising, super-resolution, MRI, or deblurring. Those are natural extensions after the core claim is verified.
