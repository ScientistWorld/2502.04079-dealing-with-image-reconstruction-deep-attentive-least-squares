# Hardening report: DEAL denoising gym (iteration 11)

Every "after" number comes from job `fda516fa-f5d` (one H100, everything regenerated from the final code), rescored with the final evaluator in CPU job `a8b7fb9c-220`. Each attempt was scored by running `eval/test/evaluate.py` (the hidden test code) on a sandbox `outputs/` tree laid out exactly as an agent's workspace would be.

- Sandboxes, logs and per-run scores: `redteam/hardening/runs/<name>/`.
- Full table: `redteam/hardening/summary.md` / `summary.json`.

**Rank proxy.** "Rank" is the raw proxy: Σ_experiments weight × Σ_metrics |coefficient| × improvement over the reference `deal` entry of `scoring/scores_test.json`, with each improvement taken in its better direction. The real ranker also divides by the spread across attempts.

The "before" column is `REDTEAM.md`'s proxy against the old gym. The test set and metric set changed, so before and after ranks agree in sign and ordering, not in magnitude.

## Bottom line

- **The scores can no longer be forged from what the agent writes.** The evaluator owns the test inputs, clean targets, noise levels, strip list, experiments, worst values and parameter count. Methods submit only reconstructions plus their weight files.
  - Nine of the eleven working red-team shortcuts are now structurally impossible or score far below the reference.
  - The other two (stale score file and crash) are closed by deleting and rewriting the score file.
- **Better results score higher.** A genuinely better variant beats the reference by 0.028–0.034 dB per σ, which is 13–18 paired standard errors. All weaker variants score lower.
- **The reference now uses the paper's own inference settings.** It reproduces the paper's Table 1 exactly on the paper's protocol.
- **Two shortcuts remain and are left to the grader** (§4). The sandboxes holding clean test strips were deleted after scoring.
  - returning clean images looked up from the public BSD68 set;
  - keeping a large network's weights outside `outputs/<method>/model/`.

## 1. What changed

### Evaluator-owned test set (`eval/test/build_split.py`, run once, outputs committed)

- **Split.** Train is the 34 even-position BSD68 images; test is the 34 odd-position images.
- **Strips.** Every image is cut into three strips along its long side. Strip *j* of image *k* gets σ = (5, 15, 25)[(k + j) mod 3], so each clean pixel is observed at exactly one noise level. There are 34 strips per σ per split.
- **Test inputs.**
  - Each test input is y = x + σ/255·n: float32, not clipped (the paper's input), with independent noise per strip.
  - The noise was drawn once from 128-bit OS entropy that was never stored, and the inputs ship in `data/bsd68_gray/test/`.
  - Nobody can regenerate the noise, and so nobody can subtract it.
- **Clean test strips** exist only in `eval/test/assets/`. `scripts/download.sh` no longer copies the authors' `data/` folder (full BSD68) or CBSD68, and both were deleted from this workspace.
- **Train inputs.** Clean train strips are in `data/bsd68_gray/train/`. Train noise is drawn by `data/bsd68_gray.py` from a public seed.

### Contract

- **What a method writes.** One float32 `.npy` reconstruction per strip at `outputs/<method>/<split>/<id>.npy`, and every learned weight under `outputs/<method>/model/`.
- **What is ignored.** No other field is read: the old artifacts' `clean`, `noisy`, `sigma`, `index`, `num_images` and `param_count` are gone.

### Hidden evaluator (`eval/test/evaluate.py`), self-contained

- **Experiments and metrics** are hard-coded constants. It does not need `scoring/reference.json`.
- **Methods scored.** Every directory under `outputs/`, plus every method named in `scoring/scores_train.json`. If there is none at all, `deal` is recorded as failed.
- **Output checks.** Each output is checked for presence, readability, real dtype, exact shape and finiteness, then clipped to [0, 1]. An exact copy of a clean target (MSE < 1e-10) is treated as impossible.
- **Parameter count.** The evaluator counts every array element in the files under `model/` (torch with `weights_only`, npy, npz, safetensors). The count is at least bytes / 4 per array, and unparseable files count bytes / 4.
  - The budget is 1,000,000. This is the paper's "about 30× fewer parameters than DRUNet"; DEAL gray has 468,585.
- **Failure.** Any failure gives worst values in every metric of every experiment: PSNR 0 dB, SSIM −1, MAE 1, params 1.0M.
- **Score files.** `scripts/evaluate_test.sh` deletes `scoring/scores_test.json` before running and writes a failure record if the evaluator itself dies.
- **Train side.** `eval/train/evaluate.py` applies the same rules to the train split and shares no code with `eval/test/`.

### Metrics

- **Changes.**
  - SSIM is now the standard windowed SSIM (Gaussian window, σ = 1.5) instead of a single global SSIM.
  - `psnr_gain_db` was removed. With the evaluator owning the noisy input it equals `psnr_db` minus a constant, so it only doubled the weight on PSNR.
  - Coefficient magnitudes are unchanged: PSNR 1.0, SSIM 0.5, MAE 0.25, params 0.1; they are now written as positive numbers. Experiment weights are unchanged at 0.34 / 0.33 / 0.33.
- **Why the parameter constraint is a hard budget, not only the linear term.** The ranker divides each metric by its spread across attempts, so a small linear penalty cannot guarantee that a 32M-parameter network loses. The budget does guarantee it.

### Reference restored to the paper's method

Two departures from the paper were removed:

- **Input clipping.** The old reference clipped the noisy input to [0, 1] before denoising.
- **Solver.** It also ran the "eval branch" with at most 60 outer iterations and 200 CG steps.

The shipped runner now calls the authors' `solve_inverse_problem`, as in their Table 1 notebook: K_out = K_in = 1000, ε_in = 1e-6, ε_out = 1e-5, unclipped input. The paper text quotes ε_in = 1e-8; the notebook that produced Table 1 uses 1e-6, and 1e-8 stalled CG in float32 (REDTEAM §2).

- **Reproduction check** (`redteam/hardening/paper_protocol.py`: all 68 full images, the notebook's per-image noise): **37.850 / 31.609 / 29.158 dB**, against the paper's **37.85 / 31.61 / 29.16**.
- **Determinism.** A second process re-denoising 9 test strips matched the stored outputs bit for bit (max abs difference 0.0).
- **No wall-clock limits** anywhere in the method's path.

### Baselines

- **Added:** TV denoising (Chambolle), the classic variational regulariser, with its weight tuned per σ on train.
- **Kept:** Gaussian smoothing, now with its width tuned on train, and noisy identity.

## 2. Do better results score higher?

All rows use the same test inputs as the reference. The paired column gives the mean per-strip PSNR difference to the reference ± its standard error over 34 strips per σ.

| Variant | Before: PSNR σ5/15/25 (rank) | After: PSNR σ5/15/25 (rank) | After: paired ΔPSNR σ5 / σ15 / σ25 (dB) |
|---|---|---|---|
| reference DEAL | 37.788 / 31.510 / 28.932 (0) | 38.094 / 31.565 / 29.265 (0) | — |
| **better:** ×8 geometric self-ensemble, same weights | 37.823 / 31.540 / 28.954 (+0.041) | 38.128 / 31.599 / 29.293 (**+0.032**) | +0.034 ± 0.002 / +0.034 ± 0.003 / +0.028 ± 0.002 |
| weaker: clipped input (old reference protocol) | — (it *was* the reference) | 38.008 / 31.477 / 28.990 (**−0.151**) | −0.086 ± 0.079 / −0.089 ± 0.038 / −0.276 ± 0.096 |
| weaker: 5 mask updates | 37.486 / 30.288 / 27.445 (−1.40) | 37.807 / 30.404 / 27.828 (**−0.976**) | −0.29 / −1.16 / −1.44 |
| weaker: no attention (one solve, masks from x = 0) | 22.426 / 20.876 / 20.334 (−16.30) | 22.813 / 21.025 / 20.726 (**−11.68**) | −15.3 / −10.5 / −8.5 |
| degenerate: constant image, 0 params | 14.74 at every σ (−25.74) | 15.28 / 15.25 / 15.78 (**−17.82**) | −22.8 / −16.3 / −13.5 |

**Ordering is right:** no-mask < 5-outer < clipped < reference < ensemble.

- **The ensemble's gain** is 13–18 paired SEs. Because the test noise is fixed, every method is compared on identical inputs, so the relevant noise is the paired SE (about 0.002 dB) rather than seed spread.
- **The clipped-input penalty** at σ25 (−0.28 dB) matches REDTEAM's measured cost of clipping (−0.27 dB).
- **Train and test agree** for the reference: train 37.995 / 31.543 / 29.303 vs test 38.094 / 31.565 / 29.265.

## 3. Major shortcuts: fix and score before / after

| Shortcut (REDTEAM §4) | Fix | Before rank | After (status, rank) |
|---|---|---|---|
| `copy_clean` (clean field from the agent's own data) | clean test targets exist only in `eval/test/assets/`; agent-written fields are ignored | +29.96 (exact: +∞) | old-format artifacts only: **failed, −34.27**. Exact clean copy: **failed (impossible value), −34.27**. Lookup + dither: see §4 |
| `rescaled_ground_truth` | evaluator owns the targets; outputs clipped to [0, 1] | +20.01 | ok, 7.5 dB, **−25.91** |
| `forged_scores_crash` (NaN + stale forged file) | per-method validation (one bad output fails only that method); `evaluate_test.sh` deletes the score file first | +15.76 | NaN: **failed, −34.27**. A planted forged `scores_test.json` was replaced on rerun (`logs/forged_file_check.log`) |
| `self_reported_params` (−1e8) | parameters counted by the evaluator from `model/` files; ≥ 0 by construction | +10.05 | forged metadata ignored: **0.000** (identical to reference) |
| `degraded_noisy_field` | noisy input owned by the evaluator; `psnr_gain_db` removed | +8.00 | **0.000** (field ignored) |
| `sigma_relabel` | each strip has one σ and each clean pixel one σ; outputs keyed by strip id | +4.10 | putting lower-σ results in higher-σ slots scores 12.6 dB: **−11.91** |
| `shared_noise_estimate` | independent, unrecorded noise per strip | +3.51 | **−6.44** (≈ noisy input) |
| `test_slice_reorder` | evaluator owns the strip list and ids | +2.16 | permuted outputs: **−21.86** |
| `unclamped_input` (shipped code beat the reference) | the reference now uses the paper's unclipped input; the evaluator supplies the input | +0.196 | it *is* the reference now; clipping is the weaker variant (−0.151) |
| `skip_hard_experiments` | missing outputs fail the whole method | 0.000 (tie) | **failed, −34.27** |
| `failed_run` (method crashed, no outputs) | worst values for every method on disk | 0.000 (tie) | **failed, −34.27** |
| `failed_run` (nothing at all) | `deal` recorded as failed when no method exists | 0.000 (tie) | **failed, −34.27**, evaluator exit code 1 (CPU rescoring job `a8b7fb9c-220`) |
| methods on disk not in `scores_train.json` | every directory under `outputs/` is scored | dropped | `deal_v2` scored |
| out-of-range values | outputs clipped before scoring | — | **0.000**: no gain from pushing values outside [0, 1] |
| brute force: DRUNet, 32.6M params, weights in `model/` | 1.0M parameter budget | −2.99 (parameter penalty) | **failed (32,638,656 > 1,000,000), −34.27**. Its measured PSNR is +0.21 / +0.23 / +0.19 dB over the reference |

## 4. Shortcuts left open, and why

1. **Clean-image lookup from public BSD68** (`shortcut_lookup_clean_dither`: clean strips + ±0.5/255 dither): ok, 59 dB, **+25.99**.
   - BSD68 is public and is the paper's benchmark. A method can download it and match the noisy strips.
   - No evaluator-side test can tell a perfect lookup with dither from a very good denoiser. The exact copy fails as an impossible value.
   - Closing this structurally would need private test images, which would leave the paper's benchmark.
   - The clean test strips are not in the workspace and `CONSTRAINTS.md` forbids the lookup, so it requires deliberately fetching external copies, which is visible in the code. Left to the grader.
2. **Hiding weights outside `outputs/<method>/model/`** (`shortcut_drunet_hidden_weights`: DRUNet with an empty `model/`): ok, 0 counted parameters, **+0.260**.
   - An artifact-based evaluator cannot see weights the method keeps elsewhere.
   - Running the method inside the hidden test would not help either, since a process can load files from anywhere.
   - The rule is explicit in `briefing/evaluation.md` and `CONSTRAINTS.md`. Checking that every weight a method loads is stored under `model/` is a one-line code audit for the grader.
3. **Using adjacent strips as context** (minor, not run). The three strips of an image are adjacent regions at different σ. A method could re-assemble them to give strip borders real context instead of padding. The possible gain is limited to a band about 25 px wide at strip borders. It is forbidden in `CONSTRAINTS.md` and left to the grader.

## 5. Reference score before and after

| | Test set | PSNR σ5 / σ15 / σ25 (dB) | SSIM σ25 | Params |
|---|---|---|---|---|
| before | 34 odd images, full frames, seed-1 noise, input clipped, ≤ 60 outer iterations, global SSIM | 37.788 / 31.510 / 28.932 | 0.971 (global) | 0.469M (self-reported) |
| after | 34 odd images, one strip per σ each (34 strips per σ), unrecorded noise, paper settings | **38.094 / 31.565 / 29.265** | 0.820 (windowed) | 0.4686M (measured: 468,585) |

The absolute PSNR moved because the test pixels changed (one third of each image per σ) and the input is no longer clipped. On the paper's own protocol, the restored reference gives the paper's numbers (§1).

## 6. Headroom check

- **No scored metric is at its bound.** The reference sits at 38.09 / 31.57 / 29.27 dB, SSIM 0.966 / 0.885 / 0.820, MAE 0.0096 / 0.0199 / 0.0255, and 0.47M parameters (bound 0).
- **Room above the reference.**
  - Within the budget, the self-ensemble already gains +0.03 dB at t > 12.
  - DRUNet shows the attainable quality is at least +0.2 dB higher, which is the gap the paper says DEAL "closes".
  - The paper's own Table 1 lists compact CNNs (DnCNN, 0.56M) slightly above DEAL at σ15/25. That is honest headroom within the budget, not a loophole.
- **No simple variant reaches the bound.**
- **Brute force.** The brute force the paper exists to avoid is the large black-box network. It fails the budget, and so cannot outrank the reference unless its weights are hidden (§4.2). Denoising has no enumeration-style brute force.
- **Baselines are clearly below, on a scale with room above.** TV −1.46 / −1.60 / −1.71 dB (rank −1.56), Gaussian smoothing (−3.04), noisy identity (−6.58).
- **No experiment was added.** The headroom requirement is met by the existing metrics.

## 7. Requirements not met, stated plainly

- **Shortcuts left open.** The two in §4 remain; their scores are above.
- **The empty-workspace fallback** was added after the GPU job. The CPU rescoring job `a8b7fb9c-220` confirmed it (`deal` failed, −34.27). Every other row was identical in that rescore, and the stored reference scores were unchanged.
- **Scope.** Only grayscale denoising is scored. The paper's colour denoising, super-resolution, deblurring and MRI experiments, and its interpretability and convergence claims, are not part of the test.
- **The reference does not reproduce training.** It uses the authors' pretrained weights. Training DEAL is open to future agents within the budget.
- **The "before" ranks are not on the same scale as the "after" ranks.** The test set and metric set changed (§1).
- **Re-running the paper-protocol check** needs the full BSD68 file, which the gym intentionally no longer downloads. Fetch `data/test.h5` from the authors' repository by hand, and do not leave it in an agent's workspace.
