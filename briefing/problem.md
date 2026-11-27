# Problem Definition

**Task.** Recover clean grayscale natural images from measurements corrupted by additive white Gaussian noise of known standard deviation σ ∈ {5, 15, 25} (0–255 scale).

**Inputs.** Each input is y = x + (σ/255)·n, where x is the clean image in [0, 1] and n ~ N(0, I). y is float32 and is not clipped, so it can leave [0, 1]. The noise level of every input is given.

**Data.** The data is BSD68, cut into strips (`data/README.md`):

- Train: 102 strips (34 images × 3) with clean targets.
- Test: 102 strips with noisy inputs only; their clean targets are held out.
- Each clean pixel appears at exactly one noise level.

**Output.** One reconstruction per input strip, with the same height × width, as close as possible to the clean strip.

**Model-size constraint.** The model must stay compact: at most 1.0 million learned parameters. That is roughly 30× fewer than large black-box denoisers such as DRUNet (32.6M).

**Research question.** Can a compact image-reconstruction method close the quality gap to heavily parameterised deep denoisers?
