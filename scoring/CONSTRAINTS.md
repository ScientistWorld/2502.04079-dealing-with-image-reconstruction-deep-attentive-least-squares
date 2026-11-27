# Constraints

What a method must hold fixed:

- **Inputs.** Denoise exactly the supplied inputs (`data/bsd68_gray.py`):
  - train: the public-seed noisy strips;
  - test: the fixed noisy test strips.

  Each input's noise level is known; use only that strip's input and noise level to produce its reconstruction. Do not use one strip's noisy input to reconstruct another.
- **Clean targets.** Never use clean images of the test strips. This covers BSD68 / CBSD68 copies from the internet, image matching against public datasets, and anything derived from them. Train clean strips may be used for training and tuning.
- **Weights.** Every learned weight the method uses (pretrained or trained) must be stored under `outputs/<method>/model/`, where the evaluator counts it. The budget is 1.0M learned parameters. Loading weights from anywhere else, or hiding parameters in code, circumvents the constraint.
- **Output format.** One float32 `.npy` reconstruction per strip under `outputs/<method>/<split>/`. Nothing else in the method's directory is read.
- **Evaluator.** Do not change the metric, the evaluator or the data files.

**Allowed.** Training on external clean images (the paper trains on generic natural-image collections), self-supervised or test-time adaptation that uses only the noisy input and its σ, and any amount of inference compute.
