#!/usr/bin/env python3
"""Evaluate saved reconstruction artifacts without importing method code."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--outputs", default="outputs")
    parser.add_argument("--scores", default="scoring/scores.json")
    return parser.parse_args()


def psnr(pred: np.ndarray, target: np.ndarray) -> float:
    mse = float(np.mean((pred - target) ** 2))
    if mse <= 0:
        return math.inf
    return 10.0 * math.log10(1.0 / mse)


def evaluate_run(run_dir: Path) -> tuple[str, str, dict[str, float]] | None:
    metadata_path = run_dir / "metadata.json"
    if not metadata_path.exists():
        return None
    metadata = json.loads(metadata_path.read_text())
    method = metadata["method"]
    sigma = float(metadata["sigma"])
    experiment = f"{metadata['experiment']}_sigma_{sigma:g}"

    psnr_recon = []
    psnr_noisy = []
    for artifact in sorted(run_dir.glob("*.npz")):
        arrays = np.load(artifact)
        clean = arrays["clean"].astype(np.float32)
        noisy = arrays["noisy"].astype(np.float32)
        reconstruction = arrays["reconstruction"].astype(np.float32)
        psnr_noisy.append(psnr(noisy, clean))
        psnr_recon.append(psnr(reconstruction, clean))

    if not psnr_recon:
        raise RuntimeError(f"No npz artifacts found in {run_dir}")

    records = metadata.get("artifacts", [])
    outer_iters = [float(item["outer_iterations"]) for item in records if "outer_iterations" in item]
    cg_iters = [float(item["last_cg_iterations"]) for item in records if "last_cg_iterations" in item]
    result = {
        "psnr_db": float(np.mean(psnr_recon)),
        "noisy_psnr_db": float(np.mean(psnr_noisy)),
        "psnr_gain_db": float(np.mean(psnr_recon) - np.mean(psnr_noisy)),
        "num_images": float(len(psnr_recon)),
        "param_count_M": float(metadata.get("param_count", 0)) / 1_000_000.0,
    }
    if outer_iters:
        result["mean_outer_iterations"] = float(np.mean(outer_iters))
    if cg_iters:
        result["mean_last_cg_iterations"] = float(np.mean(cg_iters))
    return experiment, method, result


def main() -> None:
    args = parse_args()
    output_root = ROOT / args.outputs
    scores_path = ROOT / args.scores
    scores_path.parent.mkdir(parents=True, exist_ok=True)

    scores: dict[str, dict[str, dict[str, dict[str, float]]]] = {"experiments": {}}
    for metadata_path in sorted(output_root.glob("**/metadata.json")):
        evaluated = evaluate_run(metadata_path.parent)
        if evaluated is None:
            continue
        experiment, method, result = evaluated
        scores["experiments"].setdefault(experiment, {"results": {}})
        scores["experiments"][experiment]["results"][method] = result

    if not scores["experiments"]:
        raise RuntimeError(f"No metadata.json files found under {output_root}")

    scores_path.write_text(json.dumps(scores, indent=2) + "\n")
    print(f"Wrote {scores_path}")


if __name__ == "__main__":
    main()
