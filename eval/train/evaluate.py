#!/usr/bin/env python3
"""Train-split evaluation of BSD68 grayscale denoising outputs (the visible development split).

Same contract and metrics as the hidden test split; only the strips differ.

A method is every directory outputs/<name>/. It must provide outputs/<name>/train/<strip_id>.npy
for every train strip in data/bsd68_gray/train/manifest.json: a finite real array of the strip's
height x width (a leading singleton axis is accepted). Values are clipped to [0, 1] before scoring.
Learned parameters are counted from the weight files under outputs/<name>/model/ and must not
exceed the budget. A missing, unreadable, mis-shaped or non-finite output, an exact copy of the
clean target, or an over-budget model fails the method: it gets the worst value of every metric.

Writes scoring/scores_train.json (scored metrics) and scoring/artifact_metrics_train.json
(per-strip PSNR, diagnostics, failure reasons).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import traceback
from pathlib import Path

import numpy as np
from skimage.metrics import structural_similarity

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from data.bsd68_gray import load_clean, load_inputs, manifest  # noqa: E402

SPLIT = "train"
EXPERIMENTS = {
    5: "denoising_bsd68_gray_sigma_5",
    15: "denoising_bsd68_gray_sigma_15",
    25: "denoising_bsd68_gray_sigma_25",
}
PARAM_BUDGET = 1_000_000
WORST = {"psnr_db": 0.0, "ssim": -1.0, "mean_absolute_error": 1.0, "param_count_M": PARAM_BUDGET / 1e6}
MIN_MSE = 1e-10


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--outputs", default="outputs")
    parser.add_argument("--scores", default="scoring/scores_train.json")
    parser.add_argument("--details", default="scoring/artifact_metrics_train.json")
    return parser.parse_args()


def tensor_like_count(numel: int, nbytes: int) -> int:
    return int(max(numel, math.ceil(nbytes / 4)))


def count_in_object(obj) -> int:
    try:
        import torch

        if isinstance(obj, torch.Tensor):
            return tensor_like_count(obj.numel(), obj.numel() * obj.element_size())
    except ImportError:
        pass
    if isinstance(obj, np.ndarray):
        return tensor_like_count(obj.size, obj.nbytes)
    if isinstance(obj, dict):
        return sum(count_in_object(v) for v in obj.values())
    if isinstance(obj, (list, tuple, set)):
        return sum(count_in_object(v) for v in obj)
    if isinstance(obj, bool) or obj is None:
        return 0
    if isinstance(obj, (int, float, complex)):
        return 1
    if isinstance(obj, (str, bytes, bytearray)):
        return math.ceil(len(obj) / 4)
    return 0


def count_weight_file(path: Path) -> tuple[int, str]:
    suffix = path.suffix.lower()
    size = path.stat().st_size
    try:
        if suffix == ".npy":
            arr = np.load(path, mmap_mode="r", allow_pickle=False)
            return tensor_like_count(arr.size, arr.nbytes), "npy"
        if suffix == ".npz":
            with np.load(path, allow_pickle=False) as archive:
                return sum(tensor_like_count(archive[k].size, archive[k].nbytes) for k in archive.files), "npz"
        if suffix == ".safetensors":
            with open(path, "rb") as handle:
                header = json.loads(handle.read(int.from_bytes(handle.read(8), "little")))
            total = 0
            for name, info in header.items():
                if name != "__metadata__":
                    numel = int(np.prod(info["shape"])) if info["shape"] else 1
                    total += tensor_like_count(numel, info["data_offsets"][1] - info["data_offsets"][0])
            return total, "safetensors"
        if suffix in {".pt", ".pth", ".ckpt", ".bin", ".tar"}:
            import torch

            return count_in_object(torch.load(path, map_location="cpu", weights_only=True)), "torch"
    except Exception as exc:
        return math.ceil(size / 4), f"bytes/4 ({type(exc).__name__})"
    return math.ceil(size / 4), "bytes/4"


def model_parameters(model_dir: Path) -> tuple[int, dict]:
    if not model_dir.exists():
        return 0, {}
    files, total = {}, 0
    for path in sorted(model_dir.rglob("*")):
        if path.is_file():
            n, how = count_weight_file(path)
            files[str(path.relative_to(model_dir))] = [n, how]
            total += n
    return total, files


def to_psnr(mse: float) -> float:
    return 10.0 * math.log10(1.0 / mse)


def check_output(path: Path, shape: tuple[int, int]):
    if not path.is_file():
        return None, "missing"
    try:
        arr = np.load(path, allow_pickle=False)
    except Exception as exc:
        return None, f"unreadable ({type(exc).__name__})"
    if not isinstance(arr, np.ndarray) or arr.dtype.kind not in "fiu":
        return None, "not a real-valued array"
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    if tuple(arr.shape) != tuple(shape):
        return None, f"shape {tuple(arr.shape)} != {tuple(shape)}"
    arr = arr.astype(np.float64)
    if not np.all(np.isfinite(arr)):
        return None, "non-finite values"
    return arr, None


def score_method(method_dir: Path, strips: list[dict], clean: dict, noisy: dict) -> dict:
    reasons = []
    try:
        n_params, files = model_parameters(method_dir / "model")
    except Exception as exc:
        n_params, files = PARAM_BUDGET + 1, {"error": [0, repr(exc)]}
        reasons.append(f"parameter count failed: {exc!r}")
    if n_params > PARAM_BUDGET:
        reasons.append(f"{n_params} learned parameters exceed the budget of {PARAM_BUDGET}")
    acc = {s: {"psnr": [], "ssim": [], "mae": [], "noisy_psnr": [], "oor": []} for s in EXPERIMENTS}
    per_strip, problems = {}, {}
    for strip in strips:
        sid, sigma = strip["id"], int(strip["sigma"])
        out, problem = check_output(method_dir / SPLIT / f"{sid}.npy", (strip["height"], strip["width"]))
        if problem:
            problems.setdefault(problem, []).append(sid)
            continue
        target = clean[sid]
        acc[sigma]["oor"].append(float(np.mean((out < 0) | (out > 1))))
        out = np.clip(out, 0.0, 1.0)
        mse = float(np.mean((out - target) ** 2))
        if mse < MIN_MSE:
            problems.setdefault("exact copy of the clean target", []).append(sid)
            continue
        per_strip[sid] = to_psnr(mse)
        acc[sigma]["psnr"].append(per_strip[sid])
        acc[sigma]["ssim"].append(float(structural_similarity(
            target, out, data_range=1.0, gaussian_weights=True, sigma=1.5, use_sample_covariance=False)))
        acc[sigma]["mae"].append(float(np.mean(np.abs(out - target))))
        acc[sigma]["noisy_psnr"].append(to_psnr(max(float(np.mean((noisy[sid] - target) ** 2)), 1e-20)))
    for problem, ids in problems.items():
        reasons.append(f"{len(ids)} train outputs: {problem} (e.g. {', '.join(ids[:3])})")
    failed = bool(reasons)
    scores, diagnostics = {}, {}
    for sigma, exp in EXPERIMENTS.items():
        a = acc[sigma]
        scores[exp] = dict(WORST) if failed else {
            "psnr_db": float(np.mean(a["psnr"])),
            "ssim": float(np.mean(a["ssim"])),
            "mean_absolute_error": float(np.mean(a["mae"])),
            "param_count_M": n_params / 1e6,
        }
        diagnostics[exp] = {
            "num_scored_strips": len(a["psnr"]),
            "measured_psnr_db": float(np.mean(a["psnr"])) if a["psnr"] else None,
            "noisy_psnr_db": float(np.mean(a["noisy_psnr"])) if a["noisy_psnr"] else None,
            "mean_out_of_range_fraction": float(np.mean(a["oor"])) if a["oor"] else None,
        }
    return {"status": "failed" if failed else "ok", "reasons": reasons, "param_count": n_params,
            "param_files": files, "scores": scores, "diagnostics": diagnostics, "per_strip_psnr_db": per_strip}


def main() -> int:
    args = parse_args()
    outputs = ROOT / args.outputs
    strips = manifest(SPLIT)
    clean = {s["id"]: load_clean(s["id"]).astype(np.float64) for s in strips}
    noisy = {sid: arr.astype(np.float64) for sid, _, arr in load_inputs(SPLIT)}
    methods = sorted(p.name for p in outputs.iterdir() if p.is_dir() and not p.name.startswith((".", "_"))) \
        if outputs.is_dir() else []

    scores = {"slice": SPLIT, "experiments": {exp: {"results": {}} for exp in EXPERIMENTS.values()}}
    details = {"slice": SPLIT, "num_strips": len(strips), "param_budget": PARAM_BUDGET,
               "worst_values": WORST, "methods": {}}
    failures = {}
    for name in methods:
        try:
            result = score_method(outputs / name, strips, clean, noisy)
        except Exception as exc:
            result = {"status": "failed", "reasons": [f"evaluator error: {exc!r}"],
                      "scores": {exp: dict(WORST) for exp in EXPERIMENTS.values()},
                      "traceback": traceback.format_exc()}
        for exp, values in result["scores"].items():
            scores["experiments"][exp]["results"][name] = values
        if result["status"] != "ok":
            failures[name] = result["reasons"]
        details["methods"][name] = result
        print(f"{name}: {result['status']} " + ("; ".join(result["reasons"]) if result["reasons"] else
              " ".join(f"{e[-8:]}={v['psnr_db']:.3f}" for e, v in result["scores"].items())), flush=True)
    if failures:
        scores["_failures"] = failures
    if not methods:
        scores["_status"] = "no methods found under outputs/"

    for path, payload in ((ROOT / args.details, details), (ROOT / args.scores, scores)):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=1 if path == ROOT / args.details else 2) + "\n")
    print(f"Wrote {ROOT / args.scores} ({len(methods)} methods, {len(failures)} failed)")
    return 0 if methods else 1


if __name__ == "__main__":
    sys.exit(main())
