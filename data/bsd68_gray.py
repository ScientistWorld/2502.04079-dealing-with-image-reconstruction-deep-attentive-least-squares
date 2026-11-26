"""Inputs of the BSD68 grayscale Gaussian-denoising benchmark (and clean targets for train).

Layout (built once by the gym, committed under data/bsd68_gray/):
  train/manifest.json          strips: id, sigma, height, width (+ the BSD68 image they come from)
  train/clean/<id>.png         clean train strips, 8-bit grayscale (pixel value / 255)
  test/manifest.json           strips: id, sigma, height, width
  test/noisy_sigma_<s>.npz     noisy test inputs, float32, keyed by strip id

Every input is y = x + (sigma / 255) * n with n ~ N(0, I), x in [0, 1], NOT clipped. Each clean
pixel appears at exactly one noise level. Train noisy inputs are drawn here from a public seed
(pass another seed to get fresh noise for training); the test noisy inputs are fixed files and the
clean test strips are not part of the workspace.

A method writes one float32 reconstruction per input strip to outputs/<method>/<split>/<id>.npy
(same height x width as the input) and keeps every learned weight it uses under
outputs/<method>/model/ (see briefing/evaluation.md).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).resolve().parent / "bsd68_gray"
SIGMAS = (5, 15, 25)
SPLITS = ("train", "test")
TRAIN_NOISE_SEED = 0


def manifest(split: str) -> list[dict]:
    """Strip records (id, sigma, height, width, ...) of a split, in canonical order."""
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}")
    return json.loads((DATA_DIR / split / "manifest.json").read_text())["strips"]


def load_clean(strip_id: str) -> np.ndarray:
    """Clean train strip as float32 in [0, 1]. Only train targets are available."""
    path = DATA_DIR / "train" / "clean" / f"{strip_id}.png"
    if path.is_file():
        from PIL import Image

        with Image.open(path) as image:
            return np.asarray(image.convert("L"), dtype=np.float32) / np.float32(255.0)
    path = path.with_suffix(".npy")
    if path.is_file():
        return np.load(path, allow_pickle=False).astype(np.float32)
    raise FileNotFoundError(f"no clean target for {strip_id!r} (only train targets are public)")


def noisy_train_strip(strip: dict, seed: int = TRAIN_NOISE_SEED) -> np.ndarray:
    """Noisy version of one train strip; deterministic in (seed, strip id)."""
    clean = load_clean(strip["id"]).astype(np.float64)
    rng = np.random.default_rng([int(seed), *strip["id"].encode()])
    noise = rng.standard_normal(clean.shape) * (float(strip["sigma"]) / 255.0)
    return (clean + noise).astype(np.float32)


def load_inputs(split: str, seed: int = TRAIN_NOISE_SEED) -> list[tuple[str, float, np.ndarray]]:
    """[(strip_id, sigma, noisy float32 array)] for every strip of the split.

    `seed` only affects the train split (the test inputs are fixed files).
    """
    strips = manifest(split)
    if split == "train":
        return [(s["id"], float(s["sigma"]), noisy_train_strip(s, seed)) for s in strips]
    archives: dict[int, np.lib.npyio.NpzFile] = {}
    out = []
    try:
        for s in strips:
            sigma = int(s["sigma"])
            if sigma not in archives:
                archives[sigma] = np.load(DATA_DIR / "test" / f"noisy_sigma_{sigma}.npz", allow_pickle=False)
            out.append((s["id"], float(sigma), np.asarray(archives[sigma][s["id"]], dtype=np.float32)))
    finally:
        for archive in archives.values():
            archive.close()
    return out


def output_path(method_dir: Path, split: str, strip_id: str) -> Path:
    """Where the evaluator looks for the reconstruction of one strip."""
    return Path(method_dir) / split / f"{strip_id}.npy"


def save_output(method_dir: Path, split: str, strip_id: str, reconstruction: np.ndarray) -> Path:
    """Atomically write one reconstruction (float32, H x W)."""
    path = output_path(method_dir, split, strip_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".partial.npy")
    np.save(tmp, np.asarray(reconstruction, dtype=np.float32))
    tmp.replace(path)
    return path
