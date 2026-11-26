#!/usr/bin/env python3
"""Reproduction check on the paper's own protocol (not part of the gym's scoring).

Runs the shipped DEAL inference (method/run_deal_denoising.py `solve`, default = the authors'
solve_inverse_problem settings) on all 68 full BSD68 images with the noise of the authors'
notebook (np.random.seed(0) before every image, y not clipped) and reports the mean PSNR per
sigma next to the paper's Table 1 values (37.85 / 31.61 / 29.16).
Needs the full BSD68 file, which only the builder's copy of the DEAL repo data provides.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "method"))

import run_deal_denoising as runner  # noqa: E402

PAPER = {5: 37.85, 15: 31.61, 25: 29.16}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--h5", default="data/downloads/official_DEAL_assets/data/test.h5")
    p.add_argument("--out", default="redteam/hardening/paper_protocol.json")
    a = p.parse_args()
    args = argparse.Namespace(n_out=1000, n_in=1000, eps_in=1e-6, eps_out=1e-5)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = runner.load_model(ROOT / "data/downloads/official_DEAL_assets/trained_models/deal_gray.pth", device)
    with h5py.File(ROOT / a.h5, "r") as h5:
        images = [np.asarray(h5[k], dtype=np.float32) for k in sorted(h5.keys())]
    result = {}
    for sigma in (5, 15, 25):
        t0, psnrs = time.time(), []
        for img in images:
            np.random.seed(0)
            noise = np.random.normal(0, sigma / 255.0, img.shape).astype(np.float32)
            y = torch.from_numpy(img + noise).to(device).reshape(1, 1, *img.shape[-2:])
            x, _, _ = runner.solve(model, y, float(sigma), args)
            mse = float(torch.mean((x[0, 0].cpu() - torch.from_numpy(img).reshape(img.shape[-2:])) ** 2))
            psnrs.append(10 * math.log10(1 / mse))
        result[str(sigma)] = {"mean_psnr_db": float(np.mean(psnrs)),
                              "mean_of_rounded_psnr_db": float(np.mean(np.round(psnrs, 2))),
                              "paper_db": PAPER[sigma], "n_images": len(psnrs),
                              "seconds": round(time.time() - t0, 1)}
        print(sigma, result[str(sigma)], flush=True)
        (ROOT / a.out).write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
