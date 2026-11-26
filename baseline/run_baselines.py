#!/usr/bin/env python3
"""Classical, parameter-free baselines for the BSD68 grayscale denoising benchmark.

  noisy_identity      returns the noisy input
  gaussian_smoothing  isotropic Gaussian blur; blur width tuned per noise level on train
  tv_denoising        total-variation denoising (Chambolle); weight tuned per noise level on train

The single hyperparameter per noise level is chosen by mean train PSNR over a fixed grid and then
applied to train and test. Outputs: outputs/<baseline>/<split>/<strip_id>.npy. No learned weights,
so no model/ directory. The tuning record is written to outputs/<baseline>/logs/tuning.json.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter
from skimage.restoration import denoise_tv_chambolle

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.bsd68_gray import SIGMAS, load_clean, load_inputs, save_output  # noqa: E402

GRIDS = {
    "gaussian_smoothing": [0.4, 0.55, 0.7, 0.85, 1.0, 1.2, 1.45, 1.75, 2.1],
    "tv_denoising": [0.008, 0.012, 0.018, 0.027, 0.04, 0.06, 0.09, 0.13],
}


def apply(name: str, y: np.ndarray, value: float | None) -> np.ndarray:
    y64 = y.astype(np.float64)
    if name == "noisy_identity":
        return y64
    if name == "gaussian_smoothing":
        return gaussian_filter(y64, sigma=value, mode="reflect")
    if name == "tv_denoising":
        return denoise_tv_chambolle(y64, weight=value)
    raise ValueError(name)


def psnr(x: np.ndarray, ref: np.ndarray) -> float:
    return 10.0 * math.log10(1.0 / float(np.mean((np.clip(x, 0, 1) - ref) ** 2)))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--outputs", default="outputs")
    parser.add_argument("--methods", nargs="+", default=["noisy_identity", "gaussian_smoothing", "tv_denoising"])
    args = parser.parse_args()

    train = load_inputs("train")
    test = load_inputs("test")
    clean = {sid: load_clean(sid).astype(np.float64) for sid, _, _ in train}
    for name in args.methods:
        method_dir = ROOT / args.outputs / name
        chosen: dict[float, float | None] = {}
        tuning: dict[str, dict] = {}
        for sigma in SIGMAS:
            if name not in GRIDS:
                chosen[sigma] = None
                continue
            strips = [(sid, y) for sid, s, y in train if s == sigma]
            table = {v: float(np.mean([psnr(apply(name, y, v), clean[sid]) for sid, y in strips]))
                     for v in GRIDS[name]}
            chosen[sigma] = max(table, key=table.get)
            tuning[str(sigma)] = {"grid_mean_train_psnr": table, "chosen": chosen[sigma]}
            print(f"[{name}] sigma={sigma}: chosen {chosen[sigma]} (train PSNR {table[chosen[sigma]]:.3f})", flush=True)
        for split, inputs in (("train", train), ("test", test)):
            for sid, sigma, y in inputs:
                save_output(method_dir, split, sid, apply(name, y, chosen[int(sigma)]).astype(np.float32))
        (method_dir / "logs").mkdir(parents=True, exist_ok=True)
        (method_dir / "logs" / "tuning.json").write_text(json.dumps(tuning, indent=1) + "\n")
        print(f"[{name}] wrote train/test outputs", flush=True)


if __name__ == "__main__":
    main()
