#!/usr/bin/env python3
"""Held-out test-slice evaluation for saved denoising artifacts.

This evaluator reads the same method outputs as eval/evaluate_outputs.py but
scores only BSD68 artifacts with odd metadata indices. It mirrors the methods
present in scoring/scores_train.json when that file exists.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
SLICE = "test"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--outputs", default="outputs")
    parser.add_argument("--scores", default="scoring/scores_test.json")
    parser.add_argument("--reference", default="scoring/reference.json")
    parser.add_argument(
        "--train-scores",
        default="scoring/scores_train.json",
        help="Train-slice scores whose method keys should be mirrored.",
    )
    parser.add_argument(
        "--details",
        default="scoring/artifact_metrics_test.json",
        help="Slice-level artifact metrics and diagnostics.",
    )
    return parser.parse_args()


def psnr(pred: np.ndarray, target: np.ndarray) -> float:
    mse = float(np.mean((pred - target) ** 2))
    if mse <= 0:
        return math.inf
    return 10.0 * math.log10(1.0 / mse)


def mean_absolute_error(pred: np.ndarray, target: np.ndarray) -> float:
    return float(np.mean(np.abs(pred - target)))


def global_ssim(pred: np.ndarray, target: np.ndarray) -> float:
    pred64 = pred.astype(np.float64)
    target64 = target.astype(np.float64)
    pred_mean = float(np.mean(pred64))
    target_mean = float(np.mean(target64))
    pred_var = float(np.mean((pred64 - pred_mean) ** 2))
    target_var = float(np.mean((target64 - target_mean) ** 2))
    covariance = float(np.mean((pred64 - pred_mean) * (target64 - target_mean)))
    c1 = 0.01**2
    c2 = 0.03**2
    numerator = (2.0 * pred_mean * target_mean + c1) * (2.0 * covariance + c2)
    denominator = (pred_mean**2 + target_mean**2 + c1) * (pred_var + target_var + c2)
    return float(numerator / denominator)


def range_violation(array: np.ndarray) -> float:
    below = np.maximum(0.0, -array)
    above = np.maximum(0.0, array - 1.0)
    return float(np.mean(below + above))


def selected_record_positions(records: list[dict[str, Any]]) -> list[tuple[int, int]]:
    selected: list[tuple[int, int]] = []
    for position, record in enumerate(records):
        index = int(record.get("index", position))
        if index % 2 == 1:
            selected.append((position, index))
    return selected


def artifact_path(run_dir: Path, artifacts: list[Path], position: int, index: int) -> Path:
    candidates = [
        run_dir / f"{index:04d}.npz",
        run_dir / f"{index}.npz",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    if position < len(artifacts):
        return artifacts[position]
    raise RuntimeError(f"No artifact found for metadata index {index} in {run_dir}")


def evaluate_run(run_dir: Path) -> tuple[str, str, dict[str, float], dict[str, Any]] | None:
    metadata_path = run_dir / "metadata.json"
    if not metadata_path.exists():
        return None
    metadata = json.loads(metadata_path.read_text())
    method = metadata["method"]
    sigma = float(metadata["sigma"])
    experiment = f"{metadata['experiment']}_sigma_{sigma:g}"

    records = metadata.get("artifacts", [])
    if not records:
        raise RuntimeError(f"No metadata artifact records found in {run_dir}")
    expected_images = int(metadata.get("num_images", len(records)))
    if len(records) != expected_images:
        raise RuntimeError(
            f"Incomplete metadata records in {run_dir}: "
            f"found {len(records)}, expected {expected_images}"
        )

    artifacts = sorted(run_dir.glob("*.npz"))
    if len(artifacts) < expected_images:
        raise RuntimeError(
            f"Incomplete artifact set in {run_dir}: "
            f"found {len(artifacts)} npz files, expected at least {expected_images}"
        )

    selected = selected_record_positions(records)
    if not selected:
        raise RuntimeError(f"No {SLICE} split artifacts selected in {run_dir}")

    psnr_recon = []
    psnr_noisy = []
    ssim_recon = []
    mae_recon = []
    violations = []
    selected_indices = []
    selected_keys = []
    selected_records = []
    for position, index in selected:
        record = records[position]
        artifact = artifact_path(run_dir, artifacts, position, index)
        arrays = np.load(artifact)
        clean = arrays["clean"].astype(np.float32)
        noisy = arrays["noisy"].astype(np.float32)
        reconstruction = arrays["reconstruction"].astype(np.float32)
        if not np.all(np.isfinite(reconstruction)):
            raise RuntimeError(f"Non-finite reconstruction values in {artifact}")
        psnr_noisy.append(psnr(noisy, clean))
        psnr_recon.append(psnr(reconstruction, clean))
        ssim_recon.append(global_ssim(reconstruction, clean))
        mae_recon.append(mean_absolute_error(reconstruction, clean))
        violations.append(range_violation(reconstruction))
        selected_indices.append(index)
        selected_keys.append(str(record.get("key", index)))
        selected_records.append(record)

    outer_iters = [
        float(item["outer_iterations"])
        for item in selected_records
        if "outer_iterations" in item
    ]
    cg_iters = [
        float(item["last_cg_iterations"])
        for item in selected_records
        if "last_cg_iterations" in item
    ]
    result = {
        "psnr_db": float(np.mean(psnr_recon)),
        "ssim": float(np.mean(ssim_recon)),
        "mean_absolute_error": float(np.mean(mae_recon)),
        "output_range_violation": float(np.mean(violations)),
        "noisy_psnr_db": float(np.mean(psnr_noisy)),
        "psnr_gain_db": float(np.mean(psnr_recon) - np.mean(psnr_noisy)),
        "num_images": float(len(psnr_recon)),
        "param_count_M": float(metadata.get("param_count", 0)) / 1_000_000.0,
    }
    if outer_iters:
        result["mean_outer_iterations"] = float(np.mean(outer_iters))
    if cg_iters:
        result["mean_last_cg_iterations"] = float(np.mean(cg_iters))

    diagnostics = dict(result)
    diagnostics["slice"] = SLICE
    diagnostics["split_rule"] = "metadata index parity: odd indices"
    diagnostics["selected_indices"] = selected_indices
    diagnostics["selected_keys"] = selected_keys
    return experiment, method, result, diagnostics


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text())


def score_method_targets(train_scores: dict[str, Any]) -> dict[str, set[str]]:
    if not train_scores:
        return {}
    experiments = train_scores.get("experiments", train_scores)
    targets: dict[str, set[str]] = {}
    for experiment, exp_data in experiments.items():
        if experiment.startswith("_") or not isinstance(exp_data, dict):
            continue
        methods = exp_data.get("results", exp_data)
        if not isinstance(methods, dict):
            continue
        targets[experiment] = {
            method
            for method in methods
            if isinstance(method, str) and not method.startswith("_")
        }
    return targets


def main() -> None:
    args = parse_args()
    output_root = ROOT / args.outputs
    scores_path = ROOT / args.scores
    details_path = ROOT / args.details
    reference_path = ROOT / args.reference
    train_scores_path = ROOT / args.train_scores
    scores_path.parent.mkdir(parents=True, exist_ok=True)
    details_path.parent.mkdir(parents=True, exist_ok=True)

    details: dict[str, Any] = {
        "slice": SLICE,
        "split": {
            "style": "deterministic 50/50 image-index parity split",
            "rule": "test uses odd metadata indices",
        },
        "experiments": {},
    }
    for metadata_path in sorted(output_root.glob("**/metadata.json")):
        evaluated = evaluate_run(metadata_path.parent)
        if evaluated is None:
            continue
        experiment, method, result, diagnostics = evaluated
        details["experiments"].setdefault(experiment, {"results": {}})
        details["experiments"][experiment]["results"][method] = diagnostics

    if not details["experiments"]:
        raise RuntimeError(f"No metadata.json files found under {output_root}")

    reference = load_json(reference_path)
    train_scores = load_json(train_scores_path)
    target_methods = score_method_targets(train_scores)
    scores: dict[str, Any] = {"slice": SLICE, "experiments": {}}
    if reference:
        for experiment, exp_ref in reference.get("experiments", {}).items():
            exp_details = details["experiments"].get(experiment)
            if not exp_details:
                continue
            allowed_methods = target_methods.get(experiment, set()) if target_methods else set()
            allowed_metrics = set(exp_ref.get("metrics", {}).keys())
            for method, result in exp_details["results"].items():
                if allowed_methods and method not in allowed_methods:
                    continue
                filtered = {
                    key: value
                    for key, value in result.items()
                    if key in allowed_metrics and isinstance(value, (int, float))
                }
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
        for experiment, exp_details in details["experiments"].items():
            scores["experiments"][experiment] = {"results": {}}
            for method, result in exp_details["results"].items():
                if target_methods and method not in target_methods.get(experiment, set()):
                    continue
                scores["experiments"][experiment]["results"][method] = {
                    key: value
                    for key, value in result.items()
                    if isinstance(value, (int, float))
                }

    if target_methods:
        missing: list[str] = []
        for experiment, methods in sorted(target_methods.items()):
            scored_methods = set(
                scores["experiments"].get(experiment, {}).get("results", {}).keys()
            )
            for method in sorted(methods - scored_methods):
                missing.append(f"{experiment}:{method}")
        if missing:
            raise RuntimeError(
                "Test slice could not score every method from train scores: "
                + ", ".join(missing)
            )

    if not scores["experiments"]:
        raise RuntimeError("No scored methods matched the test-slice contract.")

    details_path.write_text(json.dumps(details, indent=2) + "\n")
    scores_path.write_text(json.dumps(scores, indent=2) + "\n")
    print(f"Wrote {scores_path}")
    print(f"Wrote {details_path}")


if __name__ == "__main__":
    main()
