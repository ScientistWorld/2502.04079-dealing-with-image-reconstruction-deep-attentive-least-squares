#!/usr/bin/env python3
"""Run the official DEAL denoiser on BSD68-style HDF5 data."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import h5py
import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
OFFICIAL = ROOT / "method" / "official_DEAL"
sys.path.insert(0, str(OFFICIAL))

from deal import DEAL  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/downloads/official_DEAL_assets/data/test.h5")
    parser.add_argument("--weights", default="data/downloads/official_DEAL_assets/trained_models/deal_gray.pth")
    parser.add_argument("--output-dir", default="outputs/deal_bsd68")
    parser.add_argument("--sigmas", nargs="+", type=float, default=[5.0, 15.0, 25.0])
    parser.add_argument("--max-images", type=int, default=0, help="0 means all images")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--eps-in", type=float, default=1e-6)
    parser.add_argument("--eps-out", type=float, default=1e-5)
    return parser.parse_args()


def psnr(pred: np.ndarray, target: np.ndarray) -> float:
    mse = float(np.mean((pred - target) ** 2))
    if mse <= 0:
        return math.inf
    return 10.0 * math.log10(1.0 / mse)


def load_model(weights: Path, device: torch.device) -> DEAL:
    checkpoint = torch.load(
        weights,
        map_location={"cuda:0": str(device), "cuda:1": str(device), "cuda:2": str(device), "cuda:3": str(device)},
    )
    model = DEAL(color=False).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else args.device)
    if args.device == "auto" and not torch.cuda.is_available():
        device = torch.device("cpu")

    data_path = ROOT / args.data
    weights_path = ROOT / args.weights
    out_dir = ROOT / args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    model = load_model(weights_path, device)
    param_count = sum(p.numel() for p in model.parameters())
    rng = torch.Generator(device=device).manual_seed(args.seed)

    with h5py.File(data_path, "r") as h5:
        keys = sorted(h5.keys())
        if args.max_images > 0:
            keys = keys[: args.max_images]

        for sigma in args.sigmas:
            sigma_dir = out_dir / f"sigma_{sigma:g}"
            sigma_dir.mkdir(parents=True, exist_ok=True)
            records = []
            for index, key in enumerate(keys):
                clean = np.asarray(h5[key], dtype=np.float32)
                clean_t = torch.from_numpy(clean).unsqueeze(0).to(device)
                noise = torch.randn(clean_t.shape, generator=rng, device=device) * (sigma / 255.0)
                noisy_t = torch.clamp(clean_t + noise, 0.0, 1.0)
                sigma_t = torch.tensor([[sigma]], device=device)

                with torch.no_grad():
                    recon_t = torch.clamp(model.denoise(noisy_t, sigma_t), 0.0, 1.0)

                recon = recon_t.squeeze(0).detach().cpu().numpy().astype(np.float32)
                noisy = noisy_t.squeeze(0).detach().cpu().numpy().astype(np.float32)
                np.savez_compressed(
                    sigma_dir / f"{index:04d}.npz",
                    clean=clean,
                    noisy=noisy,
                    reconstruction=recon,
                    key=key,
                )
                records.append(
                    {
                        "index": index,
                        "key": key,
                        "psnr_noisy": psnr(noisy, clean),
                        "psnr_reconstruction": psnr(recon, clean),
                        "outer_iterations": int(model.number_of_cgs),
                        "last_cg_iterations": int(model.last_cg_iter),
                    }
                )
                print(
                    f"sigma={sigma:g} image={index + 1}/{len(keys)} "
                    f"psnr={records[-1]['psnr_reconstruction']:.3f}",
                    flush=True,
                )

            metadata = {
                "method": "deal",
                "experiment": "denoising_bsd68_gray",
                "sigma": sigma,
                "seed": args.seed,
                "num_images": len(keys),
                "param_count": param_count,
                "artifacts": records,
            }
            (sigma_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
