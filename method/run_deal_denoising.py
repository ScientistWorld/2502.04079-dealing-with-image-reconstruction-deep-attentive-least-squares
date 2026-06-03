#!/usr/bin/env python3
"""Run the official DEAL denoiser on BSD68/CBSD68 data.

This runner intentionally uses the authors' released DEAL implementation and
not a reimplementation. For denoising it follows the official notebooks:
compute the learned lambda for each noise level, then call
``solve_inverse_problem`` with the identity forward operator.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import tarfile
from pathlib import Path

import h5py
import numpy as np
import torch
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
OFFICIAL = ROOT / "method" / "official_DEAL"
sys.path.insert(0, str(OFFICIAL))

from deal import DEAL  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/downloads/official_DEAL_assets/data/test.h5")
    parser.add_argument("--data-tar", default="data/downloads/cbsd68/CBSD68.tar.gz")
    parser.add_argument("--weights", default="data/downloads/official_DEAL_assets/trained_models/deal_gray.pth")
    parser.add_argument("--color-weights", default="data/downloads/official_DEAL_assets/trained_models/deal_color.pth")
    parser.add_argument("--output-dir", default="outputs/deal_bsd68")
    parser.add_argument("--mode", choices=["gray", "color"], default="gray")
    parser.add_argument("--sigmas", nargs="+", type=float, default=[5.0, 15.0, 25.0])
    parser.add_argument("--max-images", type=int, default=0, help="0 means all images")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--eps-in", type=float, default=1e-8)
    parser.add_argument("--eps-out", type=float, default=1e-5)
    return parser.parse_args()


def psnr(pred: np.ndarray, target: np.ndarray) -> float:
    mse = float(np.mean((pred - target) ** 2))
    if mse <= 0:
        return math.inf
    return 10.0 * math.log10(1.0 / mse)


def record_existing_artifact(
    path: Path,
    index: int,
    key: str,
    previous_record: dict[str, object] | None = None,
) -> dict[str, object] | None:
    try:
        with np.load(path) as arrays:
            clean = arrays["clean"].astype(np.float32)
            noisy = arrays["noisy"].astype(np.float32)
            reconstruction = arrays["reconstruction"].astype(np.float32)
    except Exception:
        path.unlink(missing_ok=True)
        return None

    record: dict[str, object] = {
        "index": index,
        "key": key,
        "psnr_noisy": psnr(noisy, clean),
        "psnr_reconstruction": psnr(reconstruction, clean),
    }
    if previous_record:
        for field in ("outer_iterations", "last_cg_iterations"):
            if field in previous_record:
                record[field] = previous_record[field]
    return record


def load_model(weights: Path, device: torch.device, *, color: bool) -> DEAL:
    checkpoint = torch.load(
        weights,
        map_location={"cuda:0": str(device), "cuda:1": str(device), "cuda:2": str(device), "cuda:3": str(device)},
    )
    model = DEAL(color=color).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model


def load_gray_images(path: Path, max_images: int) -> list[tuple[str, np.ndarray]]:
    images = []
    with h5py.File(path, "r") as h5:
        keys = sorted(h5.keys())
        if max_images > 0:
            keys = keys[:max_images]
        for key in keys:
            images.append((key, np.asarray(h5[key], dtype=np.float32)))
    return images


def load_color_images(path: Path, max_images: int) -> list[tuple[str, np.ndarray]]:
    images = []
    with tarfile.open(path, "r:gz") as archive:
        members = [
            member
            for member in archive.getmembers()
            if member.isfile() and member.name.lower().endswith(".png")
        ]
        members = sorted(members, key=lambda member: member.name)
        if max_images > 0:
            members = members[:max_images]
        for member in members:
            extracted = archive.extractfile(member)
            if extracted is None:
                continue
            with Image.open(extracted) as image:
                array = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
            images.append((member.name, np.transpose(array, (2, 0, 1))))
    return images


def main() -> None:
    args = parse_args()
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    color = args.mode == "color"
    data_path = ROOT / (args.data_tar if color else args.data)
    weights_path = ROOT / (args.color_weights if color else args.weights)
    out_dir = ROOT / args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    model = load_model(weights_path, device, color=color)
    param_count = sum(p.numel() for p in model.parameters())
    images = load_color_images(data_path, args.max_images) if color else load_gray_images(data_path, args.max_images)
    identity = lambda x: x

    for sigma in args.sigmas:
        sigma_dir = out_dir / f"sigma_{sigma:g}"
        sigma_dir.mkdir(parents=True, exist_ok=True)
        metadata_path = sigma_dir / "metadata.json"
        previous_records: dict[int, dict[str, object]] = {}
        if metadata_path.exists():
            try:
                previous_metadata = json.loads(metadata_path.read_text())
                previous_records = {
                    int(record["index"]): record
                    for record in previous_metadata.get("artifacts", [])
                    if "index" in record
                }
            except Exception:
                previous_records = {}
        records = []
        sigma_t = torch.tensor([[sigma]], device=device)
        with torch.no_grad():
            model.cal_lambda(sigma_t)
            learned_lambda = float(model.lmbda.item())

        def write_metadata() -> None:
            metadata = {
                "method": "deal",
                "experiment": "denoising_cbsd68_color" if color else "denoising_bsd68_gray",
                "sigma": sigma,
                "seed": args.seed,
                "num_images": len(images),
                "param_count": param_count,
                "learned_lambda": learned_lambda,
                "artifacts": records,
            }
            metadata_path.write_text(json.dumps(metadata, indent=2))

        for index, (key, clean) in enumerate(images):
            artifact_path = sigma_dir / f"{index:04d}.npz"
            existing_record = record_existing_artifact(
                artifact_path,
                index,
                key,
                previous_records.get(index),
            )
            if existing_record is not None:
                records.append(existing_record)
                write_metadata()
                print(
                    f"mode={args.mode} sigma={sigma:g} image={index + 1}/{len(images)} "
                    f"psnr={existing_record['psnr_reconstruction']:.3f} reused",
                    flush=True,
                )
                continue

            np.random.seed(args.seed)
            noise = np.random.normal(0, sigma / 255.0, clean.shape).astype(np.float32)
            noisy = clean + noise

            clean_t = torch.from_numpy(clean).unsqueeze(0).to(device)
            noisy_t = torch.from_numpy(noisy).unsqueeze(0).float().to(device)
            with torch.no_grad():
                recon_t = model.solve_inverse_problem(
                    noisy_t,
                    identity,
                    identity,
                    sigma,
                    learned_lambda,
                    eps_in=args.eps_in,
                    eps_out=args.eps_out,
                )

            recon = recon_t.squeeze(0).detach().cpu().numpy().astype(np.float32)
            noisy_clipped = np.clip(noisy, 0.0, 1.0).astype(np.float32)
            np.savez_compressed(
                artifact_path,
                clean=clean,
                noisy=noisy_clipped,
                reconstruction=recon,
                key=key,
            )
            records.append(
                {
                    "index": index,
                    "key": key,
                    "psnr_noisy": psnr(noisy_clipped, clean),
                    "psnr_reconstruction": psnr(recon, clean),
                    "outer_iterations": int(model.number_of_cgs),
                    "last_cg_iterations": int(model.last_cg_iter),
                }
            )
            write_metadata()
            print(
                f"mode={args.mode} sigma={sigma:g} image={index + 1}/{len(images)} "
                f"psnr={records[-1]['psnr_reconstruction']:.3f}",
                flush=True,
            )

        write_metadata()


if __name__ == "__main__":
    main()
