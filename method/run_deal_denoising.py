#!/usr/bin/env python3
"""DEAL (Deep Attentive Least Squares) denoising of the gym's BSD68 grayscale strips.

Uses the authors' released implementation (method/official_DEAL) and their pretrained grayscale
model, and follows their Table 1 inference path (official notebook test_gray_denoising.ipynb):

  lambda = learned spline lambda(sigma), model noise level = sigma;
  x_0 = 0;  repeat  M_k = M(x_k)  (attention CNN on the current reconstruction)
                    solve (I + lambda W^T M_k^2 W) x_{k+1} = y  by CG warm-started at x_k
            until ||x_{k+1} - x_k|| / ||x_k|| < eps_out;   output clip(x, 0, 1).

Defaults are the authors' settings: K_out = K_in = 1000, eps_in = 1e-6, eps_out = 1e-5, input y
not clipped (the gym supplies y = x + noise unclipped). The paper text quotes eps_in = 1e-8; the
released notebook that produced Table 1 uses 1e-6, and 1e-8 can stall CG in float32.

Non-default flags exist only for ablations/variants (`--n-out`, `--ensemble`, `--clamp-input`).

Writes outputs/<name>/<split>/<strip_id>.npy (float32) and the weights it uses to
outputs/<name>/model/ (state dict only), which is where the evaluator counts parameters.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "method" / "official_DEAL"))

from data.bsd68_gray import load_inputs, output_path, save_output  # noqa: E402
from deal import DEAL  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="deal", help="method name = directory under --outputs")
    p.add_argument("--outputs", default="outputs")
    p.add_argument("--splits", nargs="+", default=["train", "test"], choices=["train", "test"])
    p.add_argument("--weights", default="data/downloads/official_DEAL_assets/trained_models/deal_gray.pth")
    p.add_argument("--device", default="auto")
    p.add_argument("--n-out", type=int, default=1000, help="max outer (mask) updates K_out")
    p.add_argument("--n-in", type=int, default=1000, help="max CG steps per update K_in")
    p.add_argument("--eps-in", type=float, default=1e-6)
    p.add_argument("--eps-out", type=float, default=1e-5)
    p.add_argument("--ensemble", type=int, default=1, choices=[1, 8],
                   help="8 = average over the 8 flips/rotations (variant, not the paper)")
    p.add_argument("--clamp-input", action="store_true", help="clip y to [0,1] first (variant, not the paper)")
    p.add_argument("--max-strips", type=int, default=0, help="0 = all strips")
    return p.parse_args()


def load_model(weights: Path, device: torch.device) -> DEAL:
    checkpoint = torch.load(weights, map_location=device, weights_only=False)
    model = DEAL(color=False).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model


def solve(model: DEAL, y: torch.Tensor, sigma: float, args) -> tuple[torch.Tensor, int, int]:
    """One DEAL reconstruction of y (1 x 1 x H x W)."""
    with torch.no_grad():
        model.cal_lambda(torch.tensor([[sigma]], device=y.device))
        lmbda = float(model.lmbda.item())
    identity = lambda x: x  # noqa: E731  (denoising: H = H^T = I)
    if args.n_out == 1000 and args.n_in == 1000:
        x = model.solve_inverse_problem(y, identity, identity, sigma, lmbda, eps_in=args.eps_in, eps_out=args.eps_out)
        return x, int(model.number_of_cgs), int(model.last_cg_iter)
    # Same loop as DEAL.solve_inverse_problem with configurable caps (ablations only).
    model.W1.spectral_norm()
    model.cal_scaling(torch.tensor([[sigma]], device=y.device))
    model.lmbda = torch.tensor([[lmbda]], device=y.device)
    with torch.no_grad():
        c_k = y * 0
        c_k_old = c_k.clone()
        cg_iters = 0
        for m in range(args.n_out):
            model.cal_mask(c_k)
            c_k, cg_iters = model.cg(y, c_k_old, args.n_in, eps=args.eps_in, H=identity, Ht=identity)
            res = torch.norm(c_k - c_k_old) / torch.norm(c_k_old)
            c_k_old = c_k.clone()
            if (res < args.eps_out).all():
                break
    return torch.clip(c_k, 0, 1), m + 1, int(cg_iters)


def transform(x: torch.Tensor, k: int) -> torch.Tensor:
    if k >= 4:
        x = torch.flip(x, dims=[-1])
    return torch.rot90(x, k % 4, dims=[-2, -1])


def inverse_transform(x: torch.Tensor, k: int) -> torch.Tensor:
    x = torch.rot90(x, -(k % 4), dims=[-2, -1])
    if k >= 4:
        x = torch.flip(x, dims=[-1])
    return x


def main() -> None:
    args = parse_args()
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    method_dir = ROOT / args.outputs / args.name
    model = load_model(ROOT / args.weights, device)
    (method_dir / "model").mkdir(parents=True, exist_ok=True)
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()},
               method_dir / "model" / "deal_gray_state_dict.pt")
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[{args.name}] DEAL gray, {n_params} parameters, device {device}", flush=True)

    for split in args.splits:
        inputs = load_inputs(split)
        if args.max_strips > 0:
            inputs = inputs[: args.max_strips]
        log_path = method_dir / "logs" / f"{split}.jsonl"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        t_split = time.time()
        for i, (sid, sigma, noisy) in enumerate(inputs):
            path = output_path(method_dir, split, sid)
            if path.is_file():
                try:
                    if np.load(path).shape == noisy.shape:
                        continue
                except Exception:
                    pass
            t0 = time.time()
            y = torch.from_numpy(noisy).to(device)[None, None]
            if args.clamp_input:
                y = torch.clamp(y, 0.0, 1.0)
            if args.ensemble == 1:
                x, outer, cg = solve(model, y, sigma, args)
            else:
                outs, outer, cg = [], 0, 0
                for k in range(8):
                    xk, ok, ck = solve(model, transform(y, k), sigma, args)
                    outs.append(inverse_transform(xk, k))
                    outer, cg = outer + ok, max(cg, ck)
                x = torch.stack(outs).mean(0)
            save_output(method_dir, split, sid, x[0, 0].cpu().numpy())
            record = {"id": sid, "sigma": sigma, "outer_iterations": outer, "last_cg_iterations": cg,
                      "seconds": round(time.time() - t0, 2)}
            with open(log_path, "a") as handle:
                handle.write(json.dumps(record) + "\n")
            print(f"[{args.name}] {split} {i + 1}/{len(inputs)} {sid} sigma={sigma:g} outer={outer} "
                  f"cg={cg} t={record['seconds']}s", flush=True)
        print(f"[{args.name}] {split} done in {time.time() - t_split:.0f}s", flush=True)


if __name__ == "__main__":
    main()
