#!/usr/bin/env python3
"""Generate baseline denoising outputs for the DEAL gym."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/downloads/official_DEAL_assets/data/test.h5")
    parser.add_argument("--output-dir", default="outputs/baselines_bsd68")
    parser.add_argument("--sigmas", nargs="+", type=float, default=[5.0, 15.0, 25.0])
    parser.add_argument("--max-images", type=int, default=0)
    parser.add_argument("--seed", type=int, default=1)
    return parser.parse_args()


def psnr(pred: np.ndarray, target: np.ndarray) -> float:
    mse = float(np.mean((pred - target) ** 2))
    if mse <= 0:
        return math.inf
    return 10.0 * math.log10(1.0 / mse)


def record_existing_artifact(path: Path, index: int, key: str) -> dict[str, object] | None:
    try:
        with np.load(path) as arrays:
            clean = arrays["clean"].astype(np.float32)
            noisy = arrays["noisy"].astype(np.float32)
            reconstruction = arrays["reconstruction"].astype(np.float32)
    except Exception:
        path.unlink(missing_ok=True)
        return None

    return {
        "index": index,
        "key": key,
        "psnr_noisy": psnr(noisy, clean),
        "psnr_reconstruction": psnr(reconstruction, clean),
    }


def gaussian_kernel(size: int = 5, sigma: float = 1.0) -> torch.Tensor:
    coords = torch.arange(size, dtype=torch.float32) - (size - 1) / 2
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    kernel = torch.exp(-(xx.square() + yy.square()) / (2 * sigma * sigma))
    kernel = kernel / kernel.sum()
    return kernel.view(1, 1, size, size)


def main() -> None:
    args = parse_args()
    data_path = ROOT / args.data
    out_dir = ROOT / args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = torch.Generator().manual_seed(args.seed)
    kernel = gaussian_kernel()

    with h5py.File(data_path, "r") as h5:
        keys = sorted(h5.keys())
        if args.max_images > 0:
            keys = keys[: args.max_images]

        for sigma in args.sigmas:
            for method_name in ("noisy_identity", "gaussian_smoothing"):
                sigma_dir = out_dir / method_name / f"sigma_{sigma:g}"
                sigma_dir.mkdir(parents=True, exist_ok=True)
                records = []
                for index, key in enumerate(keys):
                    artifact_path = sigma_dir / f"{index:04d}.npz"
                    existing_record = record_existing_artifact(artifact_path, index, key)
                    if existing_record is not None:
                        records.append(existing_record)
                        continue

                    clean = np.asarray(h5[key], dtype=np.float32)
                    clean_t = torch.from_numpy(clean).unsqueeze(0)
                    noisy_t = torch.clamp(clean_t + torch.randn(clean_t.shape, generator=rng) * (sigma / 255.0), 0.0, 1.0)
                    if method_name == "gaussian_smoothing":
                        recon_t = F.conv2d(F.pad(noisy_t, (2, 2, 2, 2), mode="reflect"), kernel)
                    else:
                        recon_t = noisy_t
                    noisy = noisy_t.squeeze(0).numpy().astype(np.float32)
                    recon = torch.clamp(recon_t, 0.0, 1.0).squeeze(0).numpy().astype(np.float32)
                    np.savez_compressed(
                        artifact_path,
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
                        }
                    )

                metadata = {
                    "method": method_name,
                    "experiment": "denoising_bsd68_gray",
                    "sigma": sigma,
                    "seed": args.seed,
                    "num_images": len(keys),
                    "param_count": 0,
                    "artifacts": records,
                }
                (sigma_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
