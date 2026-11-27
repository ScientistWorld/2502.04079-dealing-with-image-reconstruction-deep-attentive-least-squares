> **Superseded (iteration 11):** the artifact format, split and evaluator described below were replaced. See `HARDENING.md`, `briefing/evaluation.md` and `data/README.md` for the current gym.

# Verification Report

## Initial Assessment

The workspace entered final verification at `core_claim`. The saved scores support that milestone: the paper's actual DEAL inference path has produced complete BSD68 grayscale denoising artifacts at sigma 5, 15, and 25, and the evaluator reads those artifacts without importing method code.

## Issues Found

- Critical: an optional CBSD68 color expansion had been added to `scoring/reference.json`, `scoring/TARGETS.md`, and the default method script even though no validated color artifacts or scores were present. This made the strict score contract broader than `scoring/scores.json`.
- Minor: progress and checklist notes still described the unscored color run as a staged current target.

## Fixes Applied

- Restored `scoring/reference.json` to the three completed BSD68 grayscale experiments and reset their weights to sum to 1.
- Updated `scripts/method.sh` and `scripts/reproduce.sh` so the default reproduction path regenerates only the strict scored grayscale artifacts before evaluation.
- Updated `scoring/EXPERIMENTS.md`, `scoring/TARGETS.md`, `scoring/CONSTRAINTS.md`, `PROGRESS.md`, `CHECKLIST.md`, and `MILESTONES.md` to keep CBSD68 color as optional future `core_claim_plus` work rather than part of the current contract.
- Verified `python validate.py --compare` passes, all score files contain the same three experiment keys, no committed method/eval/baseline/script code references `shared/`, and the URLs in `scripts/download.sh` resolve successfully.

## Final Judgment

The workspace is ready to serve as a research gym for the strict core claim. Improve-mode agents can build on the packaged DEAL reproduction and artifact format, and from-scratch agents can use the method-agnostic BSD68 denoising problem, data, and evaluator without seeing the method implementation.

- Milestone: core_claim
- Ready for gym use: yes
- Confidence: high
- Key limitation: strict scoring covers BSD68 grayscale denoising only; CBSD68 color and the paper's other inverse-problem tasks remain optional extensions.
