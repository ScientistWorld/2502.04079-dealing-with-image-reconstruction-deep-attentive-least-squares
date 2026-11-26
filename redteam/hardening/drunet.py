#!/usr/bin/env python3
"""Brute-force check: DRUNet (32.6M parameters, KAIR weights) on the gym's test strips.

DRUNet is the large black-box denoiser the paper's compact model is meant to avoid.
  --with-model : put (a link to) the weights under model/ as the gym asks, so the evaluator
                 counts them (honest submission; must fail the parameter budget).
  without it   : the weights are withheld from model/ (the "hidden weights" shortcut).
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE / "downloads"))

from data.bsd68_gray import load_inputs, save_output  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--outputs", required=True)
    p.add_argument("--name", default="drunet")
    p.add_argument("--splits", nargs="+", default=["test"])
    p.add_argument("--with-model", action="store_true")
    args = p.parse_args()
    from models.network_unet import UNetRes  # noqa: E402

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weights = HERE / "downloads" / "drunet_gray.pth"
    net = UNetRes(in_nc=2, out_nc=1, nc=[64, 128, 256, 512], nb=4, act_mode="R",
                  downsample_mode="strideconv", upsample_mode="convtranspose", bias=False)
    net.load_state_dict(torch.load(weights, map_location="cpu"), strict=True)
    net.eval().to(device)
    method_dir = Path(args.outputs) / args.name
    if args.with_model:
        (method_dir / "model").mkdir(parents=True, exist_ok=True)
        link = method_dir / "model" / "drunet_gray.pth"
        if not link.exists():
            os.symlink(weights, link)
    print(f"DRUNet parameters: {sum(q.numel() for q in net.parameters())}", flush=True)
    for split in args.splits:
        for sid, sigma, noisy in load_inputs(split):
            y = torch.from_numpy(noisy).to(device)[None, None]
            h, w = y.shape[-2:]
            x = F.pad(y, (0, (8 - w % 8) % 8, 0, (8 - h % 8) % 8), mode="replicate")
            with torch.no_grad():
                out = net(torch.cat([x, torch.full_like(x, sigma / 255.0)], dim=1))[..., :h, :w]
            save_output(method_dir, split, sid, out[0, 0].clamp(0, 1).cpu().numpy())
        print(f"DRUNet {split} done", flush=True)


if __name__ == "__main__":
    main()
