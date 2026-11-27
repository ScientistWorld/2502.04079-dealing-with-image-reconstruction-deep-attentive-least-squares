> **Superseded (iteration 11):** the artifact format, split and evaluator described below were replaced. See `HARDENING.md`, `briefing/evaluation.md` and `data/README.md` for the current gym.

# Design Notes

Checked the train/test evaluation split for shortcut resistance, method attachment, leakage, script wiring, and forbidden paper-agreement metrics.

Changes made:

- Added `ssim`, `mean_absolute_error`, and `output_range_violation` to both `eval/train/evaluate.py` and `eval/test/evaluate.py`. These are computed from saved candidate artifacts and give the split more angles than PSNR alone: structural preservation, robust absolute error, and valid image-range behavior.
- Added a non-finite reconstruction guard in both slice evaluators so invalid outputs fail instead of silently producing misleading scores.
- Updated `scoring/reference.json` so every live metric has `higher_is_better`, `coefficient`, and `description`. Existing experiments and published result entries were left in place.
- Confirmed `scripts/evaluate_train.sh` calls `eval/train/evaluate.py` and writes `scoring/scores_train.json`; `scripts/evaluate_test.sh` calls `eval/test/evaluate.py` and writes `scoring/scores_test.json`.
- Confirmed the evaluators read saved `.npz` artifacts and `metadata.json` rather than importing or re-running `method/`, so future methods can be scored through the artifact contract.
- Confirmed no `scoring/scores_train.json` or `scoring/scores_test.json` stubs exist.

Runtime concerns for the next iteration:

- The train/test split remains a deterministic even/odd BSD68 image-index split. This is lightweight and calibrated, but not OOD; the runner should inspect whether train/test gaps have enough variance to expose overfitting.
- The SSIM implementation is a global artifact-level SSIM, not a windowed SSIM implementation. It is dependency-free and useful for triangulation, but it should not be compared directly to paper-reported SSIM figures.
- `output_range_violation` may be nonzero for legitimate iterative methods that do not clamp reconstructions before saving. That is intentional as a weak constraint, but the runner should check that it does not dominate the score.

Static checks run:

- `bash -n scripts/evaluate_train.sh`
- `bash -n scripts/evaluate_test.sh`
- Greps for cross-slice imports, hardcoded method defaults, forbidden paper-agreement metric names, and score stubs.
