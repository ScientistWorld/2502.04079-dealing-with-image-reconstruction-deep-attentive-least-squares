# Progress

## What Works

- The paper has been analyzed and the core BSD68 denoising evaluation has been packaged.
- The official DEAL implementation is vendored in `method/official_DEAL`.
- `method/run_deal_denoising.py` loads the official pretrained grayscale checkpoint and runs DEAL's iterative mask plus conjugate-gradient denoising loop.
- `baseline/run_baselines.py` writes noisy identity and Gaussian smoothing baseline artifacts.
- `eval/evaluate_outputs.py` computes scores only from saved artifacts, writes strict `scoring/scores.json`, and writes extra sanity diagnostics to `scoring/artifact_metrics.json`.
- `python validate.py` passes before submission.
- The first GPU job ran DEAL's actual iterative denoising loop on all 68 BSD68 grayscale images at sigma 5, 15, and 25.

## Results

- Job `e2565fa5-61c` completed the method run but failed final validation because `scores.json` included local sanity baselines and diagnostic metrics that were not declared in `reference.json`.
- The completed DEAL artifacts produced mean PSNR values of 37.81, 31.46, and 28.83 dB for sigma 5, 15, and 25. The paper reports 37.85, 31.61, and 29.16 dB, respectively.
- The same artifacts show the method is substantially above the noisy input: PSNR gains were about 3.58, 6.67, and 8.35 dB for sigma 5, 15, and 25.
- `python validate.py --compare` passes after filtering `scoring/scores.json` to the reference schema. Full local sanity baselines and iteration diagnostics are preserved in `scoring/artifact_metrics.json`.

## Remaining

- Re-run the evaluator in the container after the schema fix and validate with `python validate.py --compare`.
- If the CPU validation job passes, wrap up or expand to secondary tasks such as color denoising, super-resolution, MRI, or deblurring.

## Issues

- PyTorch and NumPy are not installed on the login node, so metric regeneration is submitted as a lightweight container job.
- The first job's failure was a score-schema issue, not a method failure.

## Deviations from Paper

- The first reproduction uses the authors' released pretrained grayscale model instead of retraining DEAL from scratch. This preserves the paper's algorithm and is appropriate for reproducing the core inference claim within the available budget.
- The initial scope is BSD68 grayscale denoising only, not color denoising, super-resolution, MRI, or deblurring. Those are natural extensions after the core claim is verified.
