> **Superseded (iteration 11):** the artifact format, split and evaluator described below were replaced. See `HARDENING.md`, `briefing/evaluation.md` and `data/README.md` for the current gym.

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
- `python validate.py --compare` passes for the restored BSD68 grayscale core contract, with all three reference experiments present in `scoring/scores.json`.
- Continuation audit on 2026-06-03 verified that the implementation is not a surrogate: it calls the official DEAL model and evaluates only saved artifacts. Repo hygiene was improved by ignoring runtime job and NVIDIA cache directories.
- A 2026-06-03 expansion attempt prepared CBSD68 color denoising as a possible `core_claim_plus` target, but that optional target was deferred after repeated scheduler handoff failures and no validated color artifacts.
- The compute entrypoints now resume per sigma, preserving completed BSD68 grayscale artifacts and regenerating scores only after all strict core method artifacts are present.
- Continuation audit on 2026-06-03 found the implementation is real DEAL inference rather than a surrogate: the runner uses the official `DEAL` class, learned lambda, and identity-operator `solve_inverse_problem` path.
- `method/run_deal_denoising.py` and `baseline/run_baselines.py` now resume existing per-image `.npz` artifacts, so a preempted color sigma can continue from saved reconstructions instead of restarting the sigma.
- `scripts/run.sh` and `scripts/method.sh` now skip a sigma only when both `metadata.json` and the expected number of `.npz` artifacts are present. This prevents stale or partial metadata from hiding missing outputs.
- `scripts/run.sh` now runs the proposed DEAL artifacts before local baselines so resumed jobs spend scheduler time on missing method outputs first.
- `scripts/run.sh` is staged for scheduler resilience: each invocation completes at most one missing DEAL sigma and exits successfully until all method sigmas exist; once all three strict core sigmas are present, it regenerates scores and runs validation.
- `method/run_deal_denoising.py` now writes metadata incrementally after every image, and `eval/evaluate_outputs.py` rejects incomplete artifact counts against `metadata["num_images"]`. This makes preempted sigma runs easier to resume without risking partial scores.
- Reused DEAL artifacts now preserve previously recorded solver iteration diagnostics, and evaluation rejects incomplete metadata record counts. This keeps the constraint diagnostics intact across staged resumes.
- The staged compute scripts now require both the expected `.npz` count and the expected metadata record count before skipping a sigma, so stale metadata is rebuilt before final scoring.
- `scripts/baseline.sh` only generates local baseline artifacts; final strict scoring is deferred until method outputs are complete. This keeps `scripts/reproduce.sh` from failing early on a fresh run because the evaluator intentionally requires all strict reference experiments.
- Continuation audit found no new scheduler artifacts after the optional color submission request, so CBSD68 color was moved back out of the strict core contract.
- The current `action.yaml` was trimmed to the fields shown in `examples/end_of_turn.yaml` (`action`, `gpus`, `milestone`, `notes`) in case the scheduler action parser rejects undeclared keys.
- The staged submit milestone had been set to `method_runs` while trying to compute optional color outputs; the current packaged benchmark restores `core_claim` to the validated BSD68 grayscale result.
- `test: false` was restored in `action.yaml` to match the schema used by the earlier successful Hive submissions; no local `hive`, `sbatch`, `srun`, or `ray` command is available in this workspace.
- Continuation audit after context compaction found no new job directories and no CBSD68 color outputs. The method, downloads, setup, and staged run script still look valid for BSD68 grayscale core reproduction.
- The strict core target is the three-experiment BSD68 grayscale denoising benchmark from Table 1; CBSD68 color is a natural follow-up target rather than a blocker for `core_claim`.
- Repository hygiene cleanup removed generated `jobs/` logs and `trajectory/` traces from git tracking. They remain ignored local runtime artifacts; the benchmark source now relies on scripts, scoring files, and progress notes rather than committed scheduler logs.
- Another continuation audit found the same external blocker for the optional color expansion: `action.yaml` had been left on `submit`, but no new job directory, no CBSD68 artifacts, and no new scores appeared. Direct scheduler commands are unavailable in the mounted environment, and DEAL color inference is not allowed on the login node.
- The core score contract was restored to the verified BSD68 grayscale Table 1 denoising experiments. `python validate.py --compare` passes with all three reference experiments scored, so the workspace now reaches `core_claim`; CBSD68 color is tracked as optional `core_claim_plus` work.
- The evaluator computes every declared strict metric from saved artifacts, including SSIM, mean absolute error, PSNR gain, and parameter count, without importing from `method/`.
- Final verification restored all strict scoring and method-agnostic documentation to the three completed BSD68 grayscale experiments so `reference.json`, `scores.json`, `TARGETS.md`, and `EXPERIMENTS.md` agree.

## Remaining

- CBSD68 color denoising at sigma 25 remains the next natural expansion target. It should only move the milestone to `core_claim_plus` after complete artifacts and validated scores are produced.
- `validate.py` should enforce that every reference experiment is present in `scores.json`; the file is currently bind-mounted read-only in this session, so the next writable turn should add that completeness check if it is still absent. Until then, `eval/evaluate_outputs.py` enforces the missing-experiment gate before writing job scores, and an external JSON coverage audit confirms the current files match.
- Secondary paper tasks still outside this packaged reproduction are super-resolution, MRI reconstruction, and deblurring.
- Future expansion should add those tasks as separate experiments with task-specific references and outputs.

## Issues

- The first job's failure was a score-schema issue, not a method failure.
- No current blocker for the packaged BSD68 denoising gym.
- The login-node Python environment lacks NumPy, so `scripts/evaluate.sh` is intended to run inside the packaged container or compute job environment. A previous CPU validation job confirmed that path inside the container.
- The current `scoring/scores.json` matches every experiment in the strict core `reference.json`.
- `validate.py` is mounted read-only in the current session, which prevented adding the missing-experiment gate directly there. The job script still runs evaluation and `validate.py --compare`, while `eval/evaluate_outputs.py` rejects missing strict reference experiments before writing scores.
- The current tracked milestone is `core_claim`. The expanded six-target score file was intentionally narrowed back to the verified core claim after the scheduler repeatedly failed to run the optional color extension.

## Deviations from Paper

- The first reproduction uses the authors' released pretrained grayscale model instead of retraining DEAL from scratch. This preserves the paper's algorithm and is appropriate for reproducing the core inference claim within the available budget.
- Training is not reproduced from scratch. The paper's inference algorithm is reproduced from the authors' released weights; full retraining would require substantially more GPU time.
- CBSD68 color denoising at sigma 25 is an optional expansion target. Super-resolution, MRI, and deblurring remain out of scope for this iteration.
