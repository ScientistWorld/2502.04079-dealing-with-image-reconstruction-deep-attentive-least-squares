#!/usr/bin/env python3
"""One-time builder of the BSD68 grayscale strip benchmark (hidden test side included).

Run once by the gym builder; the outputs are committed. It must NOT be rerun to "refresh" the
test set: the test noise comes from fresh OS entropy that is never stored, so a rerun would
produce a different (and unrecorded) test set. The script refuses to overwrite existing assets.

Source: the 68 BSD68 grayscale images (official DEAL test.h5, keys sorted as strings).
  * even positions -> train split (visible), odd positions -> test split (hidden).
  * every image is cut along its long side into three equal strips (321x160 or 160x321);
    strip j of the k-th image of a split gets noise level SIGMAS[(k + j) % 3], so every
    clean pixel is observed at exactly one noise level.

Written files
  data/bsd68_gray/train/manifest.json        train strips (id, sigma, shape, source image)
  data/bsd68_gray/train/clean/<id>.png       clean train strips (8-bit, value / 255; .npy if not 8-bit)
  data/bsd68_gray/test/manifest.json         test strips (id, sigma, shape) - no source info
  data/bsd68_gray/test/noisy_sigma_<s>.npz   noisy test inputs, float32, y = x + s/255 * n
  eval/test/assets/manifest.json             hidden: test strips with source image
  eval/test/assets/clean/<id>.png            hidden: clean test strips (the test answers)
Train noisy inputs are drawn by data/bsd68_gray.py from a public seed.
"""

from __future__ import annotations

import argparse
import json
import secrets
from pathlib import Path

import h5py
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
SIGMAS = (5, 15, 25)


def cut_strips(img: np.ndarray) -> list[np.ndarray]:
    h, w = img.shape
    if w >= h:
        s = w // 3
        return [img[:, j * s:(j + 1) * s] for j in range(3)]
    s = h // 3
    return [img[j * s:(j + 1) * s, :] for j in range(3)]


def as_uint8(x: np.ndarray) -> np.ndarray | None:
    """Exact 8-bit version of an image in [0, 1], or None if it is not 8-bit valued."""
    q = np.round(x.astype(np.float64) * 255.0)
    err = float(np.abs(q / 255.0 - x.astype(np.float64)).max())
    if q.min() < 0 or q.max() > 255 or err > 1e-6:
        return None
    return q.astype(np.uint8)


def save_clean(path_stem: Path, strip: np.ndarray) -> np.ndarray:
    """Write a clean strip (PNG if 8-bit valued, else float32 .npy); return it as float64 in [0, 1]."""
    if strip.dtype == np.uint8:
        Image.fromarray(np.ascontiguousarray(strip)).save(path_stem.with_suffix(".png"))
        return strip.astype(np.float64) / 255.0
    np.save(path_stem.with_suffix(".npy"), np.ascontiguousarray(strip, dtype=np.float32))
    return strip.astype(np.float64)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--h5", default="data/downloads/official_DEAL_assets/data/test.h5")
    args = parser.parse_args()

    hidden = ROOT / "eval" / "test" / "assets"
    visible = ROOT / "data" / "bsd68_gray"
    if (hidden / "manifest.json").exists() or (visible / "test" / "manifest.json").exists():
        print("benchmark assets already exist; not rebuilding (the test noise cannot be regenerated)")
        return

    with h5py.File(ROOT / args.h5, "r") as h5:
        keys = sorted(h5.keys())
        images = [np.squeeze(np.asarray(h5[k], dtype=np.float32)) for k in keys]
    assert len(images) == 68, len(images)

    rng = np.random.default_rng(secrets.randbits(128))  # never stored
    for split, parity, prefix in (("train", 0, "tr"), ("test", 1, "te")):
        selected = [(pos, keys[pos], images[pos]) for pos in range(len(keys)) if pos % 2 == parity]
        strips_visible, strips_hidden = [], []
        noisy_by_sigma: dict[int, dict[str, np.ndarray]] = {s: {} for s in SIGMAS}
        clean_dir = (visible / "train" / "clean") if split == "train" else (hidden / "clean")
        clean_dir.mkdir(parents=True, exist_ok=True)
        for k, (pos, key, img) in enumerate(selected):
            q = as_uint8(img)
            for j, strip_q in enumerate(cut_strips(img if q is None else q)):
                sid = f"{prefix}{k:02d}{'abc'[j]}"
                sigma = SIGMAS[(k + j) % 3]
                h, w = strip_q.shape
                clean = save_clean(clean_dir / sid, strip_q)
                entry = {"id": sid, "sigma": sigma, "height": h, "width": w}
                source = {"source_index": pos, "source_key": key, "strip": j}
                if split == "train":
                    strips_visible.append({**entry, **source})
                else:
                    strips_visible.append(entry)
                    strips_hidden.append({**entry, **source})
                    noise = rng.standard_normal(clean.shape) * (sigma / 255.0)
                    noisy_by_sigma[sigma][sid] = (clean + noise).astype(np.float32)

        (visible / split).mkdir(parents=True, exist_ok=True)
        meta = {
            "split": split,
            "sigmas": list(SIGMAS),
            "description": "BSD68 grayscale strips; each clean pixel appears at exactly one noise level",
            "strips": strips_visible,
        }
        (visible / split / "manifest.json").write_text(json.dumps(meta, indent=1) + "\n")
        if split == "test":
            for sigma, arrays in noisy_by_sigma.items():
                np.savez(visible / "test" / f"noisy_sigma_{sigma}.npz", **arrays)
            hidden_meta = dict(meta, strips=strips_hidden)
            (hidden / "manifest.json").write_text(json.dumps(hidden_meta, indent=1) + "\n")
        print(f"{split}: {len(strips_visible)} strips from {len(selected)} images")


if __name__ == "__main__":
    main()
