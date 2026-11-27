# Method

The paper proposes Deep Attentive Least Squares (DEAL). DEAL defines a quadratic fields-of-experts regulariser with learned convolutional filters W and spatially varying attention masks M(x).

**Iteration.** Starting from x₀ = 0, DEAL repeatedly:

1. computes masks M(x_k) from the current reconstruction, using a shallow CNN with learned spline nonlinearities;
2. solves the quadratic subproblem (I + λ Wᵀ M(x_k)² W) x_{k+1} = y by conjugate gradients, warm-started at x_k;
3. stops when ‖x_{k+1} − x_k‖ / ‖x_k‖ < ε_out.

**Hyperparameters.** For denoising, λ comes from a learned spline of σ, and the model noise level equals σ.

**Shipped implementation.** `method/run_deal_denoising.py` uses the authors' official PyTorch source and pretrained grayscale model (468,585 parameters). It follows their Table 1 notebook settings:

- K_out = K_in = 1000, ε_in = 1e-6, ε_out = 1e-5;
- input not clipped;
- output clipped to [0, 1].

**Reproduction check.** On the paper's own protocol (all 68 full images, the notebook's noise), this code gives 37.850 / 31.609 / 29.158 dB against the paper's 37.85 / 31.61 / 29.16 (`redteam/hardening/paper_protocol.json`).

**Variant flags.** `--ensemble 8`, `--n-out` and `--clamp-input` exist for variants and ablations only.
