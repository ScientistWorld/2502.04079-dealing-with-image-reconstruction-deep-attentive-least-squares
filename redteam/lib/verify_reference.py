#!/usr/bin/env python3
"""Check that redteam/lib/ref_pipeline.py reproduces the gym's reference DEAL artifacts.

1. Replays the seed-1 GPU noise stream for all 3 x 68 images and compares the clamped noisy
   images with the `noisy` arrays stored in the reference artifacts.
2. Re-denoises the first N images of every sigma with the reference settings and compares
   the reconstructions.
3. Records the BSD68 image shapes (the shipped method/ runner reseeds numpy before every
   image, so all images of one shape share one noise realisation).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import h5py
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ref_pipeline import ROOT, deal_denoise, load_deal, psnr  # noqa: E402

REF_OUT = ROOT / "redteam" / "_gym_state" / "outputs" / "deal_bsd68"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--denoise-first", type=int, default=2)
    p.add_argument("--out", default="redteam/reference_seeds/verify_reference.json")
    args = p.parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model = load_deal(ROOT / "data/downloads/official_DEAL_assets/trained_models/deal_gray.pth", device)

    with h5py.File(ROOT / "data/downloads/official_DEAL_assets/data/test.h5", "r") as h5:
        keys = sorted(h5.keys())
        images = [(k, np.asarray(h5[k], dtype=np.float32)) for k in keys]

    report: dict = {"shapes": dict(Counter(str(c.shape) for _, c in images)), "sigmas": {}}
    rng = torch.Generator(device=device).manual_seed(1)
    for sigma in (5.0, 15.0, 25.0):
        max_noisy_diff = 0.0
        recon_checks = []
        for index, (key, clean) in enumerate(images):
            clean_t = torch.from_numpy(clean).unsqueeze(0).to(device)
            noise = torch.randn(clean_t.shape, generator=rng, device=device) * (sigma / 255.0)
            noisy_t = torch.clamp(clean_t + noise, 0.0, 1.0)
            with np.load(REF_OUT / f"sigma_{sigma:g}" / f"{index:04d}.npz") as a:
                ref_noisy = a["noisy"]
                ref_recon = a["reconstruction"]
                ref_clean = a["clean"]
            noisy = noisy_t.squeeze(0).cpu().numpy()
            max_noisy_diff = max(max_noisy_diff, float(np.abs(noisy - ref_noisy).max()))
            if index < args.denoise_first:
                r, outer, _ = deal_denoise(model, noisy_t, sigma, 60, 200, 1e-6, 1e-5)
                recon = torch.clamp(r, 0, 1).squeeze(0).cpu().numpy()
                recon_checks.append({
                    "index": index,
                    "max_abs_diff_vs_reference": float(np.abs(recon - ref_recon).max()),
                    "psnr_rerun": psnr(recon, ref_clean),
                    "psnr_reference": psnr(ref_recon, ref_clean),
                    "outer_iterations": outer,
                })
        report["sigmas"][f"{sigma:g}"] = {"max_abs_noisy_diff": max_noisy_diff, "recon_checks": recon_checks}
        print(sigma, report["sigmas"][f"{sigma:g}"], flush=True)

    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
