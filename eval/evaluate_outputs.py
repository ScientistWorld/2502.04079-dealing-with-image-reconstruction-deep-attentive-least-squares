#!/usr/bin/env python3
"""Evaluate saved reconstruction artifacts without importing method code."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from skimage.metrics import structural_similarity


ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--outputs", default="outputs")
    parser.add_argument("--scores", default="scoring/scores.json")
    parser.add_argument("--reference", default="scoring/reference.json")
    parser.add_argument(
        "--details",
        default="scoring/artifact_metrics.json",
        help="Full artifact-level metrics, including local sanity baselines.",
    )
    return parser.parse_args()


def psnr(pred: np.ndarray, target: np.ndarray) -> float:
    mse = float(np.mean((pred - target) ** 2))
    if mse <= 0:
        return math.inf
    return 10.0 * math.log10(1.0 / mse)


def ssim(pred: np.ndarray, target: np.ndarray) -> float:
    pred_s = np.squeeze(pred).astype(np.float32)
    target_s = np.squeeze(target).astype(np.float32)
    if pred_s.ndim == 2:
        return float(structural_similarity(target_s, pred_s, data_range=1.0))
    if pred_s.ndim == 3:
        channel_axis = 0 if pred_s.shape[0] in (1, 3) else -1
        return float(
            structural_similarity(
                target_s,
                pred_s,
                data_range=1.0,
                channel_axis=channel_axis,
            )
        )
    raise ValueError(f"Unsupported image shape for SSIM: {pred.shape}")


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
    ssim_recon = []
    mae_recon = []
    for artifact in sorted(run_dir.glob("*.npz")):
        arrays = np.load(artifact)
        clean = arrays["clean"].astype(np.float32)
        noisy = arrays["noisy"].astype(np.float32)
        reconstruction = arrays["reconstruction"].astype(np.float32)
        psnr_noisy.append(psnr(noisy, clean))
        psnr_recon.append(psnr(reconstruction, clean))
        ssim_recon.append(ssim(reconstruction, clean))
        mae_recon.append(float(np.mean(np.abs(reconstruction - clean))))

    if not psnr_recon:
        raise RuntimeError(f"No npz artifacts found in {run_dir}")
    expected_images = int(metadata.get("num_images", len(psnr_recon)))
    if len(psnr_recon) != expected_images:
        raise RuntimeError(
            f"Incomplete artifact set in {run_dir}: "
            f"found {len(psnr_recon)} npz files, expected {expected_images}"
        )

    records = metadata.get("artifacts", [])
    if len(records) != expected_images:
        raise RuntimeError(
            f"Incomplete metadata records in {run_dir}: "
            f"found {len(records)}, expected {expected_images}"
        )
    outer_iters = [float(item["outer_iterations"]) for item in records if "outer_iterations" in item]
    cg_iters = [float(item["last_cg_iterations"]) for item in records if "last_cg_iterations" in item]
    result = {
        "psnr_db": float(np.mean(psnr_recon)),
        "ssim": float(np.mean(ssim_recon)),
        "mean_absolute_error": float(np.mean(mae_recon)),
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
    details_path = ROOT / args.details
    reference_path = ROOT / args.reference
    scores_path.parent.mkdir(parents=True, exist_ok=True)
    details_path.parent.mkdir(parents=True, exist_ok=True)

    details: dict[str, dict[str, dict[str, dict[str, float]]]] = {"experiments": {}}
    for metadata_path in sorted(output_root.glob("**/metadata.json")):
        evaluated = evaluate_run(metadata_path.parent)
        if evaluated is None:
            continue
        experiment, method, result = evaluated
        details["experiments"].setdefault(experiment, {"results": {}})
        details["experiments"][experiment]["results"][method] = result

    if not details["experiments"]:
        raise RuntimeError(f"No metadata.json files found under {output_root}")

    # scores.json is the strict contract consumed by validate.py. Keep local
    # baselines and debugging metrics in artifact_metrics.json so future agents
    # can inspect them without breaking the paper-reference schema.
    if reference_path.exists():
        reference = json.loads(reference_path.read_text())
        scores: dict[str, dict[str, dict[str, dict[str, float]]]] = {"experiments": {}}
        for experiment, exp_ref in reference.get("experiments", {}).items():
            if experiment not in details["experiments"]:
                continue
            allowed_methods = set(exp_ref.get("results", {}).keys())
            allowed_metrics = set(exp_ref.get("metrics", {}).keys())
            for method, result in details["experiments"][experiment]["results"].items():
                if method not in allowed_methods:
                    continue
                filtered = {key: value for key, value in result.items() if key in allowed_metrics}
                if filtered:
                    scores["experiments"].setdefault(experiment, {"results": {}})
                    scores["experiments"][experiment]["results"][method] = filtered
        missing_experiments = sorted(
            experiment
            for experiment in reference.get("experiments", {})
            if experiment not in scores["experiments"]
        )
        if missing_experiments:
            raise RuntimeError(
                "Missing scored reference experiments: "
                + ", ".join(missing_experiments)
            )
    else:
        scores = details

    if not scores["experiments"]:
        raise RuntimeError(
            "No scored methods matched reference.json. Check method names in metadata."
        )

    details_path.write_text(json.dumps(details, indent=2) + "\n")
    scores_path.write_text(json.dumps(scores, indent=2) + "\n")
    print(f"Wrote {scores_path}")
    print(f"Wrote {details_path}")


if __name__ == "__main__":
    main()
