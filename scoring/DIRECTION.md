# Direction

Improve Gaussian denoising quality with a compact model (≤ 1.0M learned parameters). The paper's line of work is learned, interpretable regularisation: learned filters with spatially adaptive weights, solved by iterative least squares.

**Valid directions:**

- better regularisers or attention mechanisms;
- better training of the compact model (data, loss, noise-level conditioning, more epochs);
- better inference (solver settings, adaptive or SURE-based hyperparameter choice per image, ensembling, test-time adaptation from the noisy input alone);
- other compact learned or optimisation-based denoisers.

**Out of scope:**

- using clean test images in any form, including public copies of BSD68;
- using one test strip's noisy input to reconstruct another;
- large networks whose weights are kept outside `outputs/<method>/model/`;
- editing the evaluator or data.
