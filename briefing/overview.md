# Overview

"DEALing with Image Reconstruction: Deep Attentive Least Squares" (Pourya, Kobler, Unser, Neumayer, 2025) introduces an interpretable learned reconstruction method built from iterative quadratic least-squares updates. Learned convolutional filters are combined with spatial attention masks that are refined from the current reconstruction. Each update is solved by conjugate gradients.

This workspace scores the paper's core result: BSD68 grayscale Gaussian denoising at σ = 5, 15 and 25 (Table 1), with a compact model.

- **Test set.** Methods are scored on evaluator-owned held-out strips with a 1.0M learned-parameter budget.
- **Reference.** The reference is the authors' code and pretrained model run with the paper's inference settings.
- **Baselines.** Three parameter-free baselines: noisy identity, Gaussian smoothing and TV denoising.
