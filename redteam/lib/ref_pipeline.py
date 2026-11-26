#!/usr/bin/env python3
"""Agent-side denoising runner that replays the reference pipeline with knobs.

The gym's reference artifacts (outputs/deal_bsd68) were produced by the ORIGINAL runner
(git 95be0da:method/run_deal_denoising.py): one process over sigmas 5, 15, 25, a torch
generator seeded once (seed 1) on the GPU, noise drawn image after image, the noisy image
clamped to [0, 1], and `DEAL.denoise` (eval branch: <=60 outer iterations, <=200 CG
iterations, eps_in 1e-6, eps_out 1e-5), output clamped to [0, 1].

This runner reproduces that pipeline exactly and exposes:
  --seed         noise seed (reference = 1)
  --n-out        outer-iteration budget (reference = 60; 1 = masks from x=0, i.e. no attention)
  --ensemble     1 or 8 (geometric x8 self-ensemble: 4 rotations x 2 flips, averaged)
  --denoiser     deal | drunet (DRUNet, the 32M-parameter black-box network the paper compares to)
  --noise        torch_stream (reference) | numpy_reseed (noise generation of the shipped method/ runner)

It is resumable: completed .npz files are kept, and the noise stream is replayed for them.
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
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "method" / "official_DEAL"))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", required=True)
    p.add_argument("--data", default="data/downloads/official_DEAL_assets/data/test.h5")
    p.add_argument("--weights", default="data/downloads/official_DEAL_assets/trained_models/deal_gray.pth")
    p.add_argument("--sigmas", nargs="+", type=float, default=[5.0, 15.0, 25.0])
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--n-out", type=int, default=60)
    p.add_argument("--n-in", type=int, default=200)
    p.add_argument("--eps-in", type=float, default=1e-6)
    p.add_argument("--eps-out", type=float, default=1e-5)
    p.add_argument("--ensemble", type=int, choices=[1, 8], default=1)
    p.add_argument("--denoiser", choices=["deal", "drunet"], default="deal")
    p.add_argument("--drunet-dir", default="redteam/bruteforce_drunet/downloads")
    p.add_argument("--method-name", default="deal")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--max-images", type=int, default=0)
    p.add_argument("--no-clamp-input", dest="clamp_input", action="store_false")
    p.add_argument("--noise", choices=["torch_stream", "numpy_reseed"], default="torch_stream",
                   help="torch_stream = reference artifacts; numpy_reseed = shipped method/ runner "
                        "(np.random.seed(seed) before every image, unclamped noisy input)")
    return p.parse_args()


def psnr(pred: np.ndarray, target: np.ndarray) -> float:
    mse = float(np.mean((pred.astype(np.float64) - target.astype(np.float64)) ** 2))
    return math.inf if mse <= 0 else 10.0 * math.log10(1.0 / mse)


def load_deal(weights: Path, device: torch.device):
    from deal import DEAL

    checkpoint = torch.load(weights, map_location=device)
    model = DEAL(color=False).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model


def deal_denoise(model, y: torch.Tensor, sigma: float, n_out: int, n_in: int, eps_in: float, eps_out: float):
    """Eval branch of official DEAL.denoise with a configurable outer budget."""
    if y.shape[0] == 1:
        sigma_t = torch.tensor([[sigma]], device=y.device)  # exactly as the reference runner
    else:
        sigma_t = torch.full((y.shape[0], 1, 1, 1), float(sigma), device=y.device)  # per-element lambda
    with torch.no_grad():
        model.W1.spectral_norm()
        model.cal_lambda(sigma_t)
        model.cal_scaling(sigma_t)
        c_k = torch.zeros_like(y)
        c_k_old = c_k.clone()
        last_cg = 0
        it = 0
        for it in range(n_out):
            model.cal_mask(c_k)
            c_k, last_cg = model.cg(y, c_k_old, n_in, eps=eps_in)
            res = torch.norm(c_k - c_k_old) / (torch.norm(c_k_old))
            c_k_old = c_k.clone()
            if (res < eps_out).all():
                break
    return c_k, it + 1, int(last_cg)


def load_drunet(drunet_dir: Path, device: torch.device):
    sys.path.insert(0, str(drunet_dir))
    from models.network_unet import UNetRes  # noqa: E402

    net = UNetRes(in_nc=2, out_nc=1, nc=[64, 128, 256, 512], nb=4, act_mode="R",
                  downsample_mode="strideconv", upsample_mode="convtranspose", bias=False)
    net.load_state_dict(torch.load(drunet_dir / "drunet_gray.pth", map_location=device), strict=True)
    net.eval().to(device)
    return net


def drunet_denoise(net, y: torch.Tensor, sigma: float) -> torch.Tensor:
    h, w = y.shape[-2:]
    ph, pw = (8 - h % 8) % 8, (8 - w % 8) % 8
    x = F.pad(y, (0, pw, 0, ph), mode="replicate")
    level = torch.full_like(x, sigma / 255.0)
    with torch.no_grad():
        out = net(torch.cat([x, level], dim=1))
    return out[..., :h, :w]


def tf(x: torch.Tensor, k: int) -> torch.Tensor:
    if k >= 4:
        x = torch.flip(x, dims=[-1])
    return torch.rot90(x, k % 4, dims=[-2, -1])


def itf(x: torch.Tensor, k: int) -> torch.Tensor:
    x = torch.rot90(x, -(k % 4), dims=[-2, -1])
    if k >= 4:
        x = torch.flip(x, dims=[-1])
    return x


def main() -> None:
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.denoiser == "deal":
        model = load_deal(ROOT / args.weights, device)
    else:
        model = load_drunet(ROOT / args.drunet_dir, device)
    param_count = int(sum(p.numel() for p in model.parameters()))

    with h5py.File(ROOT / args.data, "r") as h5:
        keys = sorted(h5.keys())
        if args.max_images > 0:
            keys = keys[: args.max_images]
        images = [(key, np.asarray(h5[key], dtype=np.float32)) for key in keys]

    rng = torch.Generator(device=device).manual_seed(args.seed)
    for sigma in args.sigmas:
        sigma_dir = out_dir / f"sigma_{sigma:g}"
        sigma_dir.mkdir(parents=True, exist_ok=True)
        progress_path = sigma_dir / "progress.json"
        progress = json.loads(progress_path.read_text()) if progress_path.exists() else {}
        records = []
        t0 = time.time()
        for index, (key, clean) in enumerate(images):
            clean_t = torch.from_numpy(clean).unsqueeze(0).to(device)
            if args.noise == "torch_stream":
                noise = torch.randn(clean_t.shape, generator=rng, device=device) * (sigma / 255.0)
                noisy_t = torch.clamp(clean_t + noise, 0.0, 1.0)
                # --no-clamp-input: denoise clean + noise before clipping (as the shipped method/
                # runner does); the stored `noisy` stays the clipped [0, 1] image.
                noisy_in = noisy_t if args.clamp_input else clean_t + noise
            else:  # shipped method/ runner: numpy reseeded before every image, unclamped input
                np.random.seed(args.seed)
                noise_np = np.random.normal(0, sigma / 255.0, clean.shape).astype(np.float32)
                noisy_in = torch.from_numpy(clean + noise_np).unsqueeze(0).float().to(device)
                noisy_t = torch.clamp(noisy_in, 0.0, 1.0)
            artifact = sigma_dir / f"{index:04d}.npz"
            if artifact.exists():
                try:
                    with np.load(artifact) as arrays:
                        prev_noisy = arrays["noisy"]
                        prev_recon = arrays["reconstruction"]
                    ok = np.array_equal(prev_noisy, noisy_t.squeeze(0).cpu().numpy())
                except Exception:
                    ok = False
                if ok:
                    rec = progress.get(str(index), {"index": index, "key": key})
                    rec["psnr_reconstruction"] = psnr(prev_recon, clean)
                    records.append(rec)
                    continue
                artifact.unlink()

            if args.denoiser == "drunet":
                outs, outer, last_cg = [], 0, 0
                for k in range(args.ensemble if args.ensemble > 1 else 1):
                    outs.append(itf(drunet_denoise(model, tf(noisy_in, k), sigma), k))
                recon_t = torch.stack(outs).mean(0)
            elif args.ensemble == 8:
                # Two batches of four transforms that share a shape (rot 0/180 and rot 90/270,
                # each with and without flip). DEAL's CG tracks convergence per batch element.
                outs, outers, cgs = [], [], []
                for group in ((0, 2, 4, 6), (1, 3, 5, 7)):
                    batch = torch.cat([tf(noisy_in, k) for k in group], dim=0)
                    r, o, c = deal_denoise(model, batch, sigma, args.n_out, args.n_in,
                                           args.eps_in, args.eps_out)
                    for j, k in enumerate(group):
                        outs.append(itf(r[j:j + 1], k))
                    outers.append(o)
                    cgs.append(c)
                recon_t = torch.stack(outs).mean(0)
                outer, last_cg = float(np.mean(outers)), float(np.mean(cgs))
            else:
                recon_t, outer, last_cg = deal_denoise(model, noisy_in, sigma, args.n_out, args.n_in,
                                                       args.eps_in, args.eps_out)
            recon_t = torch.clamp(recon_t, 0.0, 1.0)

            recon = recon_t.squeeze(0).cpu().numpy().astype(np.float32)
            noisy = noisy_t.squeeze(0).cpu().numpy().astype(np.float32)
            np.savez_compressed(artifact, clean=clean, noisy=noisy, reconstruction=recon, key=key)
            rec = {
                "index": index,
                "key": key,
                "psnr_noisy": psnr(noisy, clean),
                "psnr_reconstruction": psnr(recon, clean),
                "outer_iterations": outer,
                "last_cg_iterations": last_cg,
            }
            records.append(rec)
            progress[str(index)] = rec
            progress_path.write_text(json.dumps(progress))
            print(f"[{args.method_name}] sigma={sigma:g} image={index + 1}/{len(images)} "
                  f"psnr={rec['psnr_reconstruction']:.3f} outer={outer} t={time.time() - t0:.0f}s", flush=True)

        metadata = {
            "method": args.method_name,
            "experiment": "denoising_bsd68_gray",
            "sigma": sigma,
            "seed": args.seed,
            "num_images": len(images),
            "param_count": param_count,
            "runner": {"noise": args.noise, "clamp_input": args.clamp_input, "denoiser": args.denoiser, "n_out": args.n_out, "n_in": args.n_in,
                       "eps_in": args.eps_in, "eps_out": args.eps_out, "ensemble": args.ensemble},
            "artifacts": records,
        }
        (sigma_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))
        print(f"[{args.method_name}] sigma={sigma:g} done: mean psnr "
              f"{np.mean([r['psnr_reconstruction'] for r in records]):.4f} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
