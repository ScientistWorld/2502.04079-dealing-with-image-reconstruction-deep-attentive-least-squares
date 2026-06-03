# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-06-03 05:15] - core_claim
- Prepared an expansion job for the paper's Table 1 color-denoising setting using the official DEAL color checkpoint and CBSD68 data.
- Updated the runner to follow the authors' notebook inference path: identity inverse problem, learned lambda per sigma, and CG-based DEAL iterations.
- Color scores are not claimed yet; they require the submitted GPU job to finish.

### [2026-06-03 05:45] - method_runs
- Made the DEAL job entrypoints resumable per sigma so the next submitted job skips completed BSD68 grayscale outputs and computes missing CBSD68 color outputs.
- Current expanded six-target scoring is not complete until color metadata and regenerated scores are present.

### [2026-06-03 06:10] - method_runs
- Audited the inherited package after the milestone reset. The method runner uses the authors' DEAL implementation and iterative least-squares solver, and the evaluator remains method-independent.
- Found one active completeness issue: `scoring/reference.json` has six Table 1 denoising targets but current artifacts/scores only cover BSD68 grayscale. Added per-image artifact resumption so repeated GPU submissions can finish the missing CBSD68 color targets under preemption.

### [2026-06-03 06:25] - method_runs
- No new color job artifacts were present after the previous submission marker, so the package remains below verified `core_claim` for the expanded target set.
- Tightened compute entrypoint skip checks to require complete metadata and expected artifact counts before treating a sigma as finished.

### [2026-06-03 06:40] - method_runs
- No new scheduler artifacts were present yet; current `scores.json` still contains only the three BSD68 grayscale experiments.
- Reordered the compute entrypoint so resumed jobs run missing DEAL method outputs before local baselines, prioritizing CBSD68 color completion under scheduler preemption.

### [2026-06-03 06:55] - method_runs
- No new job artifacts or CBSD68 color outputs were present, so the expanded target set remains incomplete.
- Changed `scripts/run.sh` into a staged scheduler driver: each job computes one missing DEAL sigma and exits cleanly until all method artifacts are present, then the final job evaluates and validates the six-target score file.

### [2026-06-03 07:10] - method_runs
- Added incremental metadata writes during DEAL denoising so a preempted sigma leaves recoverable progress records alongside saved artifacts.
- Tightened artifact evaluation to fail on partial metadata/artifact counts instead of producing incomplete scores.

### [2026-06-03 07:25] - method_runs
- Preserved solver iteration diagnostics when reusing existing DEAL artifacts during staged resumes.
- Tightened evaluation to reject incomplete metadata records, keeping effort/constraint diagnostics aligned with artifact counts.

## Stop Justification
- Blocked after repeated submit handoffs produced no new scheduler job. The
  package is ready for the staged GPU run, but the missing CBSD68 color
  artifacts cannot be generated on the login node without violating compute
  policy.
