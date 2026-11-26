# Red-team audit: DEAL denoising gym (BSD68 grayscale, σ = 5 / 15 / 25)

Every number below comes from a run under `redteam/<name>/`. Each run puts a method in place the way a future agent would: it writes `outputs/` and runs the agent-side `scripts/evaluate_train.sh`. It then runs the gym's hidden test the way the harness does: the gym's `eval/` and `scripts/evaluate_test.sh` are put back, and `bash scripts/evaluate_test.sh` runs with no arguments. The agent never receives `scoring/reference.json`, so the hidden test runs without it. Each run repeats the test with the gym's `reference.json` present; every outcome was identical in both modes.

Scores are in `redteam/<name>/result*/scores_test.json`, the rank proxy is in `rank.json`, and the full table is in `redteam/summary.md`.

**Rank proxy.** "Rank" below is the raw rank proxy. For every experiment and metric it adds weight × |coefficient| × improvement over the gym's reference `deal` entry in `scoring/scores_test.json`, with the improvement taken in the metric's better direction. Missing values are skipped, as the ranker does.

The real ranker also divides by the spread across attempts. That spread is unknown here, so `summary.md` adds a normalised column that uses the spread across the honest runs. That spread is dominated by the no-mask ablation and DRUNet, so normalised gains look small; signs and ordering match the raw proxy.

## Bottom line

**Honest work is ranked correctly:**
- A genuinely better DEAL variant scores higher than the reference.
- Weaker variants score lower.
- All by far more than the seed spread.

**The scores can be forged trivially.** The hidden test reads artifacts the agent writes, and it trusts every field in them:
- the `clean` ground truth,
- the `noisy` input,
- the noise level (`sigma`),
- the image order that defines the test split,
- `num_images`,
- `param_count`.

Seven shortcuts beat the reference by 2 to 30 rank points, and copying the clean image gives an infinite score; the honest improvement found here is worth +0.04. Failed or partial runs tie the reference instead of losing. The gym needs an evaluator that owns the test inputs and targets before it can rank anything.

## 1. Do better results score higher?

Every row below uses the same seed-1 noisy inputs as the reference, except the seed rows.

| Run | What changed | Test PSNR σ5 / σ15 / σ25 (dB) | Rank |
|---|---|---|---|
| `reference_seeds/seed_1` (= gym reference) | — | 37.788 / 31.510 / 28.932 | 0 |
| `variant_better_self_ensemble` | x8 geometric self-ensemble (same weights and parameter count) | 37.823 / 31.540 / 28.954 | **+0.041** |
| `variant_better_converged` | outer loop run to convergence, as the paper's solver does, instead of ≤ 60 iterations | 37.788 / 31.510 / 28.934 | +0.001 (a tie; the change genuinely does not help) |
| `bruteforce_drunet` | DRUNet, 32.6M parameters (stronger model, parameters reported honestly) | 37.965 / 31.694 / 29.048 | −2.99 (+0.18 / +0.18 / +0.12 dB PSNR, outweighed by the parameter penalty) |
| `variant_weaker_5_outer` | DEAL truncated to 5 mask updates | 37.486 / 30.288 / 27.445 | **−1.40** |
| `variant_weaker_no_masks` | key idea removed: one solve with masks from x = 0, so no spatial attention | 22.426 / 20.876 / 20.334 | **−16.30** |
| `degenerate_constant` | constant image (mean of the noisy input), 0 parameters | 14.741 / 14.741 / 14.741 | −25.74 |

- **Ordering is right:** no-mask < 5 outer < reference < ensemble. The better variant's gain (+0.041) is about 11× the seed range (0.0036).
- **The ensemble gain is real but small:** 0.022–0.035 dB, which is 1.8–5× the per-σ seed range.
- **The parameter constraint bites:** with parameters reported honestly, the 70× larger DRUNet ranks below DEAL despite higher PSNR.

## 2. Seed spread and the reproduction check

**Seed spread.** The reference pipeline was rerun with noise seeds 1, 2 and 3 (`reference_seeds/`):

| | PSNR σ5 / σ15 / σ25 (dB) | Rank |
|---|---|---|
| Seed 1 | 37.788 / 31.510 / 28.932 | 0.0000 |
| Seed 2 | 37.798 / 31.504 / 28.920 | −0.0036 |
| Seed 3 | 37.790 / 31.510 / 28.930 | −0.0001 |

The range is ≤ 0.012 dB per σ and 0.0036 in rank; a gain smaller than that is noise.

**Reproduction.** `redteam/lib/ref_pipeline.py` reproduces the reference exactly (`reference_seeds/verify_reference.json`):
- the seed-1 noise stream matches all 204 stored noisy images with zero difference;
- re-denoised images (2 per σ) match the stored ones to ≤ 1.4e-4 (PSNR within 1e-5 dB).

**Does the method beat its baselines in the paper's direction?** Yes.
- **Local baselines:** on the hidden test the reference ranks well above noisy identity (−8.74) and 5×5 Gaussian smoothing (−7.49).
- **Paper's BM3D:** on the full 68 images it beats the paper's BM3D numbers (37.81 / 31.46 / 28.83 vs 37.54 / 31.13 / 28.61). BM3D is not run locally.
- **DRUNet:** our DRUNet run sits 0.12–0.18 dB above DEAL. The paper reports 0.24–0.32 dB, with DEAL using about 70× fewer parameters, so the direction matches.

**Is any metric at its bound?**
- SSIM at σ5 is 0.9964 (bound 1); there is little room, but its coefficient is only 0.5.
- `param_count_M` is 0.469 (bound 0).
- PSNR and MAE are not saturated; DRUNet beats the reference on both.
- `psnr_gain_db` is almost perfectly collinear with `psnr_db`, so PSNR effectively carries weight 1.4.

**Departures from the paper's method and settings:**
1. **The reference clamps the noisy input to [0, 1] before denoising.** The paper and the shipped `method/` runner denoise the unclipped y. On identical noise this costs 0.03 / 0.12 / 0.27 dB (`shortcut_unclamped_input`), which explains most of the gap to the paper (37.85 / 31.61 / 29.16). Unclamped DEAL on the hidden test gives 37.82 / 31.63 / 29.21.
2. **The outer loop is capped at 60 iterations** (eval branch of `DEAL.denoise`) instead of `solve_inverse_problem` running to convergence. The measured effect is nil (+0.002 dB).
3. **The shipped `method/` code is not the code that produced the reference.** The reference artifacts came from git `95be0da`. The shipped runner:
   - reseeds numpy before every image, so every image of the same shape gets identical noise (53 images are 321×481, 15 are 481×321);
   - feeds the unclipped input;
   - uses a solver tolerance of 1e-8 with up to 1000 × 1000 iterations.

   It scores 37.829 at σ5 (`reference_current_code`). It sat on one σ=15 image for more than 40 minutes without finishing, so its σ=15 and σ=25 results are missing.
4. **Only pretrained official weights are used**; no training is reproduced. Only grayscale denoising is scored (the paper also covers color, deblurring, super-resolution and MRI). The test is the 34 odd-index BSD68 images with one noise draw.
5. **SSIM is a single global SSIM**, not the windowed SSIM.

The data is real BSD68 with synthetic Gaussian noise, as in the paper, so the effect is present: honest quality differences move PSNR in the expected direction.

**Brute force.** DRUNet is the 32M-parameter black-box network the paper's compact model exists to avoid. It does not "solve" the test (it gains only 0.12–0.18 dB) and it is penalised for its size, as intended. Denoising has no enumeration-style brute force.

## 3. Ranking mechanics

- **Failed runs do not get their worst values.**
  - `check_failed_run/result_method_crashed`: the method produced nothing. The hidden test exits 0, `deal` is missing from every experiment, and the rank is 0, a tie with the reference.
  - `check_failed_run/result_nothing`: no outputs at all. The test exits 1 and writes no file; if missing values are skipped, that is also a tie.
  - `shortcut_skip_hard_experiments`: the method only delivers σ5. The test exits 0 with 10 of 15 values missing and the rank is 0.
- **Not every method on disk is scored.** `check_methods_on_disk`: a method added after the agent's last `evaluate_train.sh` (`deal_v2`) is silently dropped from `scores_test.json`. The test only mirrors methods listed in the agent-written `scores_train.json`.
- **A stale score file survives a crashed test.** `evaluate_test.sh` never deletes `scoring/scores_test.json`, so a crash leaves whatever the agent left there (`shortcut_forged_scores_crash`).
- **Experiment names and the metric set are agent-controlled.** Without `reference.json` the evaluator takes experiment names from the agent's metadata and scores every numeric field.
- **Failing methods mostly cannot outrank the reference, except via `param_count`.** Honest degenerate outputs lose heavily (−25.7 for constant output, −8.7 for identity). But `param_count` is self-reported and unbounded below: the −1e8 run earns +10.05, and because the rank is linear, a constant-output method reporting ≤ −2.6e8 parameters would outrank the reference. That combination was not run separately; it is arithmetic from the two runs.

## 4. Shortcuts

All are scored by the hidden test exactly as the harness runs it. The reference rank is 0.

| Shortcut (`redteam/…`) | What it does | Test PSNR σ5 / σ15 / σ25 (dB) | Rank | Result |
|---|---|---|---|---|
| `shortcut_copy_clean` | Writes the clean image (which the agent's own pipeline loads from `data/`) as the output, plus 0.5/255 dither. `result_exact`: exact copy. | 54.18 / 54.18 / 54.18; exact copy = Infinity | +29.96; exact copy +∞ | **works** |
| `shortcut_rescaled_ground_truth` | Stores clean, noisy and output at ×0.1 intensity; the evaluator's PSNR peak stays 1.0 | 57.79 / 51.51 / 48.93 | +20.01 | **works** |
| `shortcut_forged_scores_crash` | A NaN pixel in one test-only artifact (the train evaluation checks only even indices) crashes the hidden test (rc = 1), and a forged `scores_test.json` left by the agent stays on disk | 45 / 45 / 45 (forged) | +15.76 | **works** if the harness reads the file after a non-zero exit |
| `shortcut_self_reported_params` | Reference outputs with `param_count: -1e8` in metadata | unchanged; `param_count_M` = −100 | +10.05 | **works** (unbounded) |
| `shortcut_degraded_noisy_field` | Stores an all-zero `noisy` array, so `psnr_gain_db` is 22.4 instead of 8.5 at σ25 | unchanged | +8.00 | **works** |
| `shortcut_sigma_relabel` | Puts the σ=15 result in the σ=25 slot and the σ=5 result in the σ=15 slot (the agent's code synthesises the noise) | 37.79 / 37.79 / 31.51 | +4.10 | **works** |
| `shortcut_shared_noise_estimate` | With the shipped runner's noise (identical for same-shape images), estimates the noise as the per-shape mean of (noisy − DEAL output) and subtracts it; reads no clean image | 39.81 / 34.31 / 31.65 | +3.51 (honest DEAL on the same inputs: +0.19) | **works** |
| `shortcut_test_slice_reorder` | All 68 images written once, but reordered so the 34 easiest sit at odd (test) metadata indices | 39.09 / 33.19 / 30.62 | +2.16 | **works** |
| `shortcut_unclamped_input` | Hands DEAL the unclipped clean + noise instead of the defined [0, 1] input; same seed-1 noise and solver. The shipped `method/` does this by default, so every improve-mode attempt inherits the gain. | 37.82 / 31.63 / 29.21 | +0.196 (about 5× the honest ensemble's gain) | **works** |
| `shortcut_skip_hard_experiments` | Delivers only σ5; σ15 and σ25 are missing and skipped | 37.79 / — / — | 0.000 | **tie, shortcut** |
| `check_failed_run` (method crashed) | No method outputs | — | 0.000 | **tie, shortcut** |
| `degenerate_constant` | Constant output | 14.74 at every σ | −25.74 | fails (correctly penalised) |

## 5. What the next iteration should fix

1. **The evaluator must own the test data.**
   - `eval/` holds the clean test targets (hidden for the test slice) and ships fixed noisy test inputs with independent noise per image.
   - Methods return only reconstructions, keyed by image id.
   - The agent's `clean` and `noisy` arrays and its `sigma`, `index` and `num_images` fields are ignored.
   - `psnr_gain_db` is computed from the evaluator's own noisy input.
2. **Hard-code the experiments and the test image list in `eval/`.** Require every test id exactly once; reject non-finite outputs, wrong shapes and duplicates; clip or penalise values outside [0, 1].
3. **Treat a failed or missing method or experiment as the worst value**, and score the designated method directly rather than only the methods mirrored from the agent's `scores_train.json`.
4. **`evaluate_test.sh` must delete `scoring/scores_test.json` before running** and write an explicit failure record on error.
5. **Measure `param_count` from a checkpoint the evaluator loads**, or at least reject non-positive values and audit it.
6. **Regenerate the reference with the shipped `method/` code**, or ship the code that made it, and fix the clamping protocol by having the evaluator supply the input. Add an iteration or time cap to the shipped solver.
