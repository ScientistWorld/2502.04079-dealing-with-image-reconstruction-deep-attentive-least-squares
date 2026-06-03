# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-03 05:15] - core_claim
- Prepared an expansion job for the paper's Table 1 color-denoising setting using the official DEAL color checkpoint and CBSD68 data.
- Updated the runner to follow the authors' notebook inference path: identity inverse problem, learned lambda per sigma, and CG-based DEAL iterations.
- Color scores are not claimed yet; they require the submitted GPU job to finish.

### [2026-06-03 05:45] - method_runs
- Made the DEAL job entrypoints resumable per sigma so the next submitted job skips completed BSD68 grayscale outputs and computes missing CBSD68 color outputs.
- Current expanded six-target scoring is not complete until color metadata and regenerated scores are present.

## Stop Justification
- Not stopping; an expansion job is being submitted.
