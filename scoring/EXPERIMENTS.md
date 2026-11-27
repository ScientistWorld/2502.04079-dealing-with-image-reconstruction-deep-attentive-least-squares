# Experiments

All three experiments ask the same question at a different noise level: how close does a compact denoiser get to the clean image?

Every experiment scores:

- reconstruction quality: PSNR, which is primary, plus SSIM and mean absolute error;
- the compactness constraint: learned parameters, counted by the evaluator, with a hard budget of 1.0M.

Inputs, clean targets and noise are fixed by the evaluator, so every method sees exactly the same inputs and differences between methods are paired.

- **`denoising_bsd68_gray_sigma_5`** (weight 0.34). Low noise (σ = 5/255). Tests whether a method removes noise without destroying fine texture. Weak smoothing already hurts here, and the noisy input itself is at about 34 dB.
- **`denoising_bsd68_gray_sigma_15`** (weight 0.33). Medium noise (σ = 15/255). Tests the trade-off between removing noise and preserving edges.
- **`denoising_bsd68_gray_sigma_25`** (weight 0.33). High noise (σ = 25/255). Tests how well structure is recovered when the noise dominates fine detail.

**Test set.** 34 held-out strips per noise level, cut from 34 BSD68 images that are not in the train split. The train split is built the same way from the other 34 images and is fully visible.

**Failure.** A method that does not deliver a valid output for every strip, copies a clean target, or exceeds the parameter budget gets the worst value of every metric.
