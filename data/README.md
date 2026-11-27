# Data

## Benchmark data (committed): `data/bsd68_gray/`

BSD68 grayscale Gaussian denoising, cut into strips. Load it with `data/bsd68_gray.py`.

- **Source.** The 68 BSD68 grayscale images, read from `data/test.h5` of the authors' repository (github.com/mehrsapo/DEAL), keys sorted.
- **Train split.** The 34 even-position images.
- **Test split.** The 34 odd-position images.
- **Strips.** Each image is cut along its long side into three equal strips (321×160 or 160×321).
- **Noise levels.** Strip *j* of the *k*-th image of a split gets σ = (5, 15, 25)[(k + j) mod 3]. Each split therefore has 34 strips per noise level, and every clean pixel appears at exactly one noise level.
- **Inputs.** y = x + (σ/255)·n, float32, not clipped.

| Path | Content |
|---|---|
| `train/manifest.json` | train strips: id, sigma, height, width, source image |
| `train/clean/<id>.png` | clean train strips (8-bit; value / 255) |
| `test/manifest.json` | test strips: id, sigma, height, width |
| `test/noisy_sigma_<s>.npz` | noisy test inputs, keyed by strip id |

- **Train noise** is drawn by `data/bsd68_gray.py` from a public seed (`load_inputs("train", seed=...)`); use other seeds to draw fresh noise for training.
- **Test noise** was drawn once, from entropy that was not recorded, by the gym's builder.
- **Clean test strips** are not part of the workspace.

## Downloads (not committed): `data/downloads/`

`scripts/download.sh` fetches the authors' pretrained DEAL weights into `data/downloads/official_DEAL_assets/trained_models/`. It deliberately does not copy the repository's `data/` folder, which contains the full BSD68 set.
