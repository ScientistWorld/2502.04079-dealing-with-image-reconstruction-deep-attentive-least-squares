# Progress

## What Works

- The paper has been analyzed and the core BSD68 denoising evaluation has been packaged.
- The official DEAL implementation is vendored in `method/official_DEAL`.
- `method/run_deal_denoising.py` loads the official pretrained grayscale and color checkpoints and runs DEAL's iterative mask plus conjugate-gradient denoising loop.
- `baseline/run_baselines.py` writes noisy identity and Gaussian smoothing baseline artifacts.
- `eval/evaluate_outputs.py` computes scores only from saved artifacts, writes strict `scoring/scores.json`, and writes extra sanity diagnostics to `scoring/artifact_metrics.json`.
- The first GPU job ran DEAL's actual iterative denoising loop on all 68 BSD68 grayscale images at sigma 5, 15, and 25.
- CPU validation job `998cdc85-f87` passed in the container and confirmed the packaged evaluator, scores, and separation checks.

## Results

- Job `e2565fa5-61c` completed the method run but failed final validation because `scores.json` included local sanity baselines and diagnostic metrics that were not declared in `reference.json`.
- The completed DEAL artifacts produced mean PSNR values of 37.81, 31.46, and 28.83 dB for sigma 5, 15, and 25. The paper reports 37.85, 31.61, and 29.16 dB, respectively.
- The same artifacts show the method is substantially above the noisy input: PSNR gains were about 3.58, 6.67, and 8.35 dB for sigma 5, 15, and 25.
- `python validate.py --compare` previously passed after filtering `scoring/scores.json` to the reference schema, but that result is stale for the expanded six-experiment target set because the current scores contain only BSD68 grayscale artifacts.
- Continuation audit on 2026-06-03 verified that the implementation is not a surrogate: it calls the official DEAL model and evaluates only saved artifacts. Repo hygiene was improved by ignoring runtime job and NVIDIA cache directories.
- Expansion prepared on 2026-06-03: `scoring/reference.json` now covers both grayscale BSD68 and color CBSD68 denoising from Table 1. The new scores require the next GPU job and are not yet claimed.
- The compute entrypoints now resume per sigma, preserving completed BSD68 grayscale artifacts and running only missing CBSD68 color outputs before regeneration and validation.
- Continuation audit on 2026-06-03 found the implementation is real DEAL inference rather than a surrogate: the runner uses the official `DEAL` class, learned lambda, and identity-operator `solve_inverse_problem` path. The audit also found the current `scores.json` is incomplete for the expanded six-experiment reference.
- `method/run_deal_denoising.py` and `baseline/run_baselines.py` now resume existing per-image `.npz` artifacts, so a preempted color sigma can continue from saved reconstructions instead of restarting the sigma.
- `scripts/run.sh` and `scripts/method.sh` now skip a sigma only when both `metadata.json` and the expected number of `.npz` artifacts are present. This prevents stale or partial metadata from hiding missing outputs.
- `scripts/run.sh` now runs the proposed DEAL artifacts before local baselines so resumed jobs spend scheduler time on missing CBSD68 color outputs first.
- `scripts/run.sh` is now staged for scheduler resilience: each invocation completes at most one missing DEAL sigma and exits successfully until all method sigmas exist; once all six are present, it regenerates scores and runs validation.
- `method/run_deal_denoising.py` now writes metadata incrementally after every image, and `eval/evaluate_outputs.py` rejects incomplete artifact counts against `metadata["num_images"]`. This makes preempted sigma runs easier to resume without risking partial scores.
- Reused DEAL artifacts now preserve previously recorded solver iteration diagnostics, and evaluation rejects incomplete metadata record counts. This keeps the constraint diagnostics intact across staged resumes.
- The staged compute scripts now require both the expected `.npz` count and the expected metadata record count before skipping a sigma, so stale metadata is rebuilt before final scoring.
- `scripts/baseline.sh` now only generates local baseline artifacts; final strict scoring is deferred until method outputs are complete. This keeps `scripts/reproduce.sh` from failing early on a fresh run because the evaluator intentionally requires all six reference experiments.
- Continuation audit found no new scheduler artifacts after the staged submission request. The current strict score gap remains the three CBSD68 color DEAL experiments; `action.yaml` is being left on `submit` so the next GPU job can compute the first missing color sigma.
- The current `action.yaml` was trimmed to the fields shown in `examples/end_of_turn.yaml` (`action`, `gpus`, `milestone`, `notes`) in case the scheduler action parser rejects undeclared keys.
- The staged submit milestone was set to `method_runs` because each job intentionally computes at most one missing DEAL color sigma; `core_claim` should only be claimed after the final stage regenerates complete six-experiment scores and validation passes.
- `test: false` was restored in `action.yaml` to match the schema used by the earlier successful Hive submissions; no local `hive`, `sbatch`, `srun`, or `ray` command is available in this workspace.
- Continuation audit after context compaction found no new job directories and no CBSD68 color outputs. The method, downloads, setup, and staged run script still look valid, so the next productive step is another GPU submission for the first missing color sigma.
- The next submit is marked as `core_claim` again because the active target is to complete the six-experiment core benchmark. The staged script still exits after one missing sigma, but repeated accepted submissions are the intended path to finish the core target under the one-hour job limit.
- Repository hygiene cleanup removed generated `jobs/` logs and `trajectory/` traces from git tracking. They remain ignored local runtime artifacts; the benchmark source now relies on scripts, scoring files, and progress notes rather than committed scheduler logs.
- Another continuation audit found the same external blocker: `action.yaml` had been left on `submit`, but no new job directory, no CBSD68 artifacts, and no new scores appeared. Direct scheduler commands are unavailable in the mounted environment, and DEAL color inference is not allowed on the login node. The workspace is therefore blocked on the external action-file submit mechanism accepting a GPU job.

## Remaining

- After the pending expansion job, color denoising should move from remaining work into reproduced results if the scores validate.
- `validate.py` should enforce that every reference experiment is present in `scores.json`; the file is currently bind-mounted read-only in this session, so the next writable turn should add that completeness check if it is still absent. Until then, `eval/evaluate_outputs.py` enforces the missing-experiment gate before writing job scores.
- Secondary paper tasks still outside this packaged reproduction are super-resolution, MRI reconstruction, and deblurring.
- Future expansion should add those tasks as separate experiments with task-specific references and outputs.

## Issues

- The first job's failure was a score-schema issue, not a method failure.
- No current blocker for the packaged BSD68 denoising gym.
- The login-node Python environment lacks NumPy, so `scripts/evaluate.sh` is intended to run inside the packaged container or compute job environment. A previous CPU validation job confirmed that path inside the container.
- The current `scoring/scores.json` was generated before adding color reference entries. It will be regenerated by the submitted job.
- `validate.py` is mounted read-only in the current session, which prevented adding the missing-experiment gate directly there. The job script still runs evaluation and `validate.py --compare`; once color outputs exist, the scores should contain all six target experiments.
- The current tracked milestone is `method_runs`, not `core_claim`, because the expanded six-target score file is incomplete.

## Deviations from Paper

- The first reproduction uses the authors' released pretrained grayscale model instead of retraining DEAL from scratch. This preserves the paper's algorithm and is appropriate for reproducing the core inference claim within the available budget.
- Training is not reproduced from scratch. The paper's inference algorithm is reproduced from the authors' released weights; full retraining would require substantially more GPU time.
- The pending expansion adds CBSD68 color denoising. Super-resolution, MRI, and deblurring remain out of scope for this iteration.
