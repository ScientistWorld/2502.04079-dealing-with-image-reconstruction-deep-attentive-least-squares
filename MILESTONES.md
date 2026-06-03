# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-06-03 00:00] - core_claim_plus
- Audited the continued workspace and verified the method uses the authors' official DEAL implementation with learned masks and conjugate-gradient least-squares updates.
- Confirmed the evaluator is artifact based and independent of `method/`; `python validate.py --compare` passes against the existing reproduced scores.
- Restored the milestone to `core_claim_plus` because the packaged results cover BSD68 grayscale denoising at sigma 5, 15, and 25.

## Stop Justification
- Completed at milestone `core_claim_plus`.
