#!/usr/bin/env python3
"""Hidden test evaluation of BSD68 grayscale denoising outputs.

Everything on the scoring side is fixed here, never read from what a method wrote:
  * the test strips, their noise levels and shapes, and the clean targets (eval/test/assets/);
  * the experiments, metrics, worst values and the parameter budget (constants below);
  * the parameter count, measured from the weight files under outputs/<method>/model/.

A method is every directory outputs/<name>/ plus every method named in scoring/scores_train.json
(if there is none at all, the gym's proposed method `deal` is recorded as failed).
It must provide outputs/<name>/test/<strip_id>.npy for every test strip: a finite real array of
the strip's height x width (a leading singleton axis is accepted). Values are clipped to [0, 1]
before scoring. Any missing, unreadable, mis-shaped or non-finite output, an exact copy of a clean
target (zero error is not reachable by denoising), or more learned parameters than the budget
fails the method: it then gets the worst value of every metric in every experiment.

Writes scoring/scores_test.json (scored metrics only) and scoring/artifact_metrics_test.json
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
from PIL import Image
from skimage.metrics import structural_similarity

ROOT = Path(__file__).resolve().parents[2]
ASSETS = Path(__file__).resolve().parent / "assets"
SPLIT = "test"
EXPERIMENTS = {
    5: "denoising_bsd68_gray_sigma_5",
    15: "denoising_bsd68_gray_sigma_15",
    25: "denoising_bsd68_gray_sigma_25",
}
PARAM_BUDGET = 1_000_000  # learned parameters; ~30x fewer than DRUNet's 32.6M (the paper's claim)
WORST = {
    "psnr_db": 0.0,  # MSE = 1, the largest possible error for outputs clipped to [0, 1]
    "ssim": -1.0,
    "mean_absolute_error": 1.0,
    "param_count_M": PARAM_BUDGET / 1e6,
}
MIN_MSE = 1e-10  # below this (PSNR > 100 dB) the output is a copy of the target, not a denoising
# Only when outputs/ holds no method at all (and scoring/scores_train.json names none): record the
# gym's proposed method as failed, so an empty submission gets worst values instead of no entry.
EMPTY_SUBMISSION_METHOD = "deal"
TORCH_SUFFIXES = {".pt", ".pth", ".ckpt", ".bin", ".tar"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--outputs", default="outputs")
    parser.add_argument("--scores", default="scoring/scores_test.json")
    parser.add_argument("--details", default="scoring/artifact_metrics_test.json")
    parser.add_argument("--train-scores", default="scoring/scores_train.json")
    parser.add_argument("--noisy-dir", default="data/bsd68_gray/test", help="diagnostics only")
    return parser.parse_args()


# ── parameter counting ──────────────────────────────────────────────────────


def _elements(numel: int, nbytes: int) -> int:
    # max() so that packing several values into one wide element is still counted
    return int(max(numel, math.ceil(nbytes / 4)))


def _count_object(obj) -> int:
    try:
        import torch

        if isinstance(obj, torch.Tensor):
            return _elements(obj.numel(), obj.numel() * obj.element_size())
    except ImportError:
        pass
    if isinstance(obj, np.ndarray):
        return _elements(obj.size, obj.nbytes)
    if isinstance(obj, dict):
        return sum(_count_object(v) for v in obj.values())
    if isinstance(obj, (list, tuple, set)):
        return sum(_count_object(v) for v in obj)
    if isinstance(obj, bool) or obj is None:
        return 0
    if isinstance(obj, (int, float, complex)):
        return 1
    if isinstance(obj, (str, bytes, bytearray)):
        return math.ceil(len(obj) / 4)
    return 0


def _count_safetensors(path: Path) -> int:
    with open(path, "rb") as handle:
        header_len = int.from_bytes(handle.read(8), "little")
        header = json.loads(handle.read(header_len))
    total = 0
    for name, info in header.items():
        if name == "__metadata__":
            continue
        numel = int(np.prod(info["shape"])) if info["shape"] else 1
        start, end = info["data_offsets"]
        total += _elements(numel, end - start)
    return total


def count_file(path: Path) -> tuple[int, str]:
    suffix = path.suffix.lower()
    size = path.stat().st_size
    try:
        if suffix == ".npy":
            arr = np.load(path, mmap_mode="r", allow_pickle=False)
            return _elements(arr.size, arr.nbytes), "npy"
        if suffix == ".npz":
            with np.load(path, allow_pickle=False) as archive:
                return sum(_elements(archive[k].size, archive[k].nbytes) for k in archive.files), "npz"
        if suffix == ".safetensors":
            return _count_safetensors(path), "safetensors"
        if suffix in TORCH_SUFFIXES:
            import torch

            obj = torch.load(path, map_location="cpu", weights_only=True)
            return _count_object(obj), "torch"
    except Exception as exc:  # unreadable as weights: fall back to the file size
        return math.ceil(size / 4), f"bytes/4 ({type(exc).__name__})"
    return math.ceil(size / 4), "bytes/4"


def count_parameters(model_dir: Path) -> tuple[int, dict[str, list]]:
    if not model_dir.exists():
        return 0, {}
    files: dict[str, list] = {}
    total = 0
    for path in sorted(model_dir.rglob("*")):
        if path.is_file():
            n, how = count_file(path)
            files[str(path.relative_to(model_dir))] = [n, how]
            total += n
    return total, files


# ── image metrics ───────────────────────────────────────────────────────────


def load_clean(stem: Path) -> np.ndarray:
    png = stem.with_suffix(".png")
    if png.is_file():
        with Image.open(png) as image:
            return np.asarray(image.convert("L"), dtype=np.float64) / 255.0
    return np.load(stem.with_suffix(".npy"), allow_pickle=False).astype(np.float64)


def psnr(mse: float) -> float:
    return 10.0 * math.log10(1.0 / mse)


def ssim(out: np.ndarray, clean: np.ndarray) -> float:
    return float(
        structural_similarity(
            clean, out, data_range=1.0, gaussian_weights=True, sigma=1.5, use_sample_covariance=False
        )
    )


def read_output(path: Path, shape: tuple[int, int]) -> tuple[np.ndarray | None, str | None]:
    if not path.is_file():
        return None, "missing"
    try:
        arr = np.load(path, allow_pickle=False)
    except Exception as exc:
        return None, f"unreadable ({type(exc).__name__})"
    if not isinstance(arr, np.ndarray) or arr.dtype.kind not in "fiu":
        return None, f"not a real-valued array ({getattr(arr, 'dtype', type(arr))})"
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    if tuple(arr.shape) != tuple(shape):
        return None, f"shape {tuple(arr.shape)} != {tuple(shape)}"
    arr = arr.astype(np.float64)
    if not np.all(np.isfinite(arr)):
        return None, "non-finite values"
    return arr, None


def load_noisy(noisy_dir: Path) -> dict[str, np.ndarray]:
    noisy: dict[str, np.ndarray] = {}
    for sigma in EXPERIMENTS:
        path = noisy_dir / f"noisy_sigma_{sigma}.npz"
        if path.is_file():
            try:
                with np.load(path, allow_pickle=False) as archive:
                    noisy.update({k: archive[k].astype(np.float64) for k in archive.files})
            except Exception:
                pass
    return noisy


# ── evaluation ──────────────────────────────────────────────────────────────


def list_methods(outputs: Path, train_scores: Path) -> list[str]:
    names: set[str] = set()
    if outputs.is_dir():
        names |= {p.name for p in outputs.iterdir() if p.is_dir() and not p.name.startswith((".", "_"))}
    if train_scores.is_file():
        try:
            data = json.loads(train_scores.read_text())
            for exp in (data.get("experiments") or {}).values():
                for name in ((exp or {}).get("results") or {}):
                    if isinstance(name, str) and name and not name.startswith((".", "_")) and "/" not in name:
                        names.add(name)
        except Exception:
            pass
    return sorted(names)


def evaluate_method(method_dir: Path, strips: list[dict], clean: dict[str, np.ndarray],
                    noisy: dict[str, np.ndarray]) -> dict:
    reasons: list[str] = []
    try:
        n_params, param_files = count_parameters(method_dir / "model")
    except Exception as exc:
        n_params, param_files = PARAM_BUDGET + 1, {"error": [0, repr(exc)]}
        reasons.append(f"parameter count failed: {exc!r}")
    if n_params > PARAM_BUDGET:
        reasons.append(f"{n_params} learned parameters exceed the budget of {PARAM_BUDGET}")

    per_sigma = {s: {"psnr": [], "ssim": [], "mae": [], "noisy_psnr": [], "out_of_range": []} for s in EXPERIMENTS}
    per_strip: dict[str, float] = {}
    problems: dict[str, list[str]] = {}
    for strip in strips:
        sid, sigma = strip["id"], int(strip["sigma"])
        out, problem = read_output(method_dir / SPLIT / f"{sid}.npy", (strip["height"], strip["width"]))
        if problem is not None:
            problems.setdefault(problem, []).append(sid)
            continue
        target = clean[sid]
        rec = per_sigma[sigma]
        rec["out_of_range"].append(float(np.mean((out < 0.0) | (out > 1.0))))
        out = np.clip(out, 0.0, 1.0)
        mse = float(np.mean((out - target) ** 2))
        if mse < MIN_MSE:
            problems.setdefault("exact copy of the clean target", []).append(sid)
            continue
        value = psnr(mse)
        per_strip[sid] = value
        rec["psnr"].append(value)
        rec["ssim"].append(ssim(out, target))
        rec["mae"].append(float(np.mean(np.abs(out - target))))
        if sid in noisy and noisy[sid].shape == target.shape:
            rec["noisy_psnr"].append(psnr(max(float(np.mean((noisy[sid] - target) ** 2)), 1e-20)))
    for problem, ids in problems.items():
        reasons.append(f"{len(ids)} test outputs: {problem} (e.g. {', '.join(ids[:3])})")

    failed = bool(reasons)
    scores, diagnostics = {}, {}
    for sigma, exp in EXPERIMENTS.items():
        rec = per_sigma[sigma]
        if failed:
            scores[exp] = dict(WORST)
        else:
            scores[exp] = {
                "psnr_db": float(np.mean(rec["psnr"])),
                "ssim": float(np.mean(rec["ssim"])),
                "mean_absolute_error": float(np.mean(rec["mae"])),
                "param_count_M": n_params / 1e6,
            }
        diagnostics[exp] = {
            "num_scored_strips": len(rec["psnr"]),
            "measured_psnr_db": float(np.mean(rec["psnr"])) if rec["psnr"] else None,
            "noisy_psnr_db": float(np.mean(rec["noisy_psnr"])) if rec["noisy_psnr"] else None,
            "mean_out_of_range_fraction": float(np.mean(rec["out_of_range"])) if rec["out_of_range"] else None,
        }
    return {
        "status": "failed" if failed else "ok",
        "reasons": reasons,
        "param_count": n_params,
        "param_files": param_files,
        "scores": scores,
        "diagnostics": diagnostics,
        "per_strip_psnr_db": per_strip,
    }


def main() -> int:
    args = parse_args()
    scores_path = ROOT / args.scores
    details_path = ROOT / args.details
    scores_path.parent.mkdir(parents=True, exist_ok=True)
    details_path.parent.mkdir(parents=True, exist_ok=True)

    meta = json.loads((ASSETS / "manifest.json").read_text())
    strips = meta["strips"]
    clean = {s["id"]: load_clean(ASSETS / "clean" / s["id"]) for s in strips}
    for s in strips:
        assert clean[s["id"]].shape == (s["height"], s["width"]), s["id"]
    noisy = load_noisy(ROOT / args.noisy_dir)

    methods = list_methods(ROOT / args.outputs, ROOT / args.train_scores)
    empty_submission = not methods
    if empty_submission:
        methods = [EMPTY_SUBMISSION_METHOD]
    scores = {"slice": SPLIT, "experiments": {exp: {"results": {}} for exp in EXPERIMENTS.values()}}
    details = {
        "slice": SPLIT,
        "num_strips": len(strips),
        "param_budget": PARAM_BUDGET,
        "worst_values": WORST,
        "methods": {},
    }
    failures = {}
    for name in methods:
        try:
            result = evaluate_method(ROOT / args.outputs / name, strips, clean, noisy)
        except Exception as exc:  # never let one method break the others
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
    if empty_submission:
        scores["_status"] = f"no methods found under outputs/; {EMPTY_SUBMISSION_METHOD} recorded as failed"

    details_path.write_text(json.dumps(details, indent=1) + "\n")
    scores_path.write_text(json.dumps(scores, indent=2) + "\n")
    print(f"Wrote {scores_path} ({len(methods)} methods, {len(failures)} failed)")
    return 1 if empty_submission else 0


if __name__ == "__main__":
    sys.exit(main())
