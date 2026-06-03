# Verification Report

## Initial Assessment

The workspace entered final verification at `core_claim`. The claimed milestone is supported by saved DEAL reconstruction artifacts for BSD68 grayscale denoising at sigma 5, 15, and 25, and the method implementation follows the paper's iterative reconstruction procedure rather than a surrogate.

## Issues Found

- Critical: `scoring/scores.json` was stale relative to the expanded scoring contract. It recorded PSNR and parameter count, but `scoring/reference.json` also scores SSIM, mean absolute error, and PSNR gain.
- Minor: method-agnostic documentation contained wording that hinted at the paper's iterative/adaptive approach rather than only the problem and evaluation.
- Minor: runtime job logs and trajectory files were tracked in git even though they are generated artifacts.

## Fixes Applied

- Updated method-agnostic documentation in `briefing/problem.md`, `briefing/evaluation.md`, and `scoring/EXPERIMENTS.md` to describe the denoising task and score contract without leaking algorithm details.
- Tightened high-level scoring guidance in `scoring/CONSTRAINTS.md` and `scoring/DIRECTION.md` so future work remains in the same problem space without prescribing the paper's implementation.
- Removed generated `jobs/` and `trajectory/` artifacts from git tracking while leaving ignored local runtime files intact.
- Regenerated `scoring/scores.json` from saved artifacts using the packaged evaluator and confirmed `python validate.py --compare` passes inside the container.

## Final Judgment

The workspace is ready to serve as a research gym for the strict core claim. Improve-mode agents can build on the packaged DEAL reproduction and artifact format, and from-scratch agents can use the method-agnostic BSD68 denoising problem, data, and evaluator without importing method code.

- Milestone: core_claim
- Ready for gym use: yes
- Confidence: high
- Key limitation: strict core scoring covers BSD68 grayscale denoising only; color denoising and other inverse problems remain optional extensions.
