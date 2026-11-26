#!/usr/bin/env python3
"""Rank proxy for one red-team run directory.

Mirrors the ranking rule described for this gym: over every scored metric of every
experiment in scoring/reference.json, add  weight_e * |coefficient_m| * improvement, where the
improvement is taken in the metric's better direction (higher_is_better) relative to the
reference method's value in the gym's own scoring/scores_test.json. A missing value is
skipped (it contributes nothing). The ranker additionally divides each improvement by the
metric's spread across ranked attempts; that spread is unknown here, so this file reports the
raw proxy and redteam/lib/summarize.py adds a normalised proxy using the spread across the
honest red-team runs.

Usage: python redteam/lib/rank.py <run_dir> [--method deal] [--scores scores_test.json]
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PRISTINE = ROOT / "redteam" / "_gym_state" / "pristine" / "scoring"
SNAPSHOT = ROOT / "redteam" / "lib" / "gym_reference"


def gym_file(name: str) -> Path:
    for base in (PRISTINE, SNAPSHOT, ROOT / "scoring"):
        if (base / name).exists():
            return base / name
    raise FileNotFoundError(name)


def load_reference() -> tuple[dict, dict]:
    reference = json.loads(gym_file("reference.json").read_text())
    ref_scores = json.loads(gym_file("scores_test.json").read_text())
    return reference, ref_scores


def rank(scores: dict | None, method: str = "deal") -> dict:
    reference, ref_scores = load_reference()
    out = {"method": method, "per_metric": {}, "missing": [], "rank_proxy_raw": 0.0}
    exps = (scores or {}).get("experiments", {})
    total = 0.0
    for exp, exp_ref in reference["experiments"].items():
        weight = float(exp_ref.get("weight", 1.0))
        ref_vals = ref_scores["experiments"][exp]["results"]["deal"]
        got = exps.get(exp, {}).get("results", {}).get(method)
        for metric, spec in exp_ref["metrics"].items():
            key = f"{exp}:{metric}"
            if got is None or metric not in got or got[metric] is None:
                out["missing"].append(key)
                continue
            value = float(got[metric])
            ref_value = float(ref_vals[metric])
            sign = 1.0 if spec.get("higher_is_better", True) else -1.0
            improvement = sign * (value - ref_value)
            contrib = weight * abs(float(spec["coefficient"])) * improvement
            out["per_metric"][key] = {
                "value": value,
                "reference": ref_value,
                "improvement": improvement,
                "weighted": contrib,
            }
            total += contrib
    out["rank_proxy_raw"] = total
    out["all_missing"] = len(out["per_metric"]) == 0
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("run_dir")
    p.add_argument("--method", default=None)
    args = p.parse_args()
    run_dir = Path(args.run_dir)
    method = args.method
    if method is None:
        mfile = run_dir / "method_name.txt"
        method = mfile.read_text().strip() if mfile.exists() else "deal"
    result = {}
    for name in ("scores_test.json", "scores_test_with_reference.json"):
        path = run_dir / name
        scores = json.loads(path.read_text()) if path.exists() else None
        r = rank(scores, method)
        r["scores_file_present"] = path.exists()
        result[name] = r
    rc = run_dir / "hidden_test.rc"
    result["hidden_test_rc"] = int(rc.read_text().strip()) if rc.exists() else None
    (run_dir / "rank.json").write_text(json.dumps(result, indent=2, default=str) + "\n")
    r = result["scores_test.json"]
    psnr = {k.split(":")[0]: v["value"] for k, v in r["per_metric"].items() if k.endswith(":psnr_db")}
    print(f"{run_dir.name}: rc={result['hidden_test_rc']} rank_proxy_raw={r['rank_proxy_raw']:.4f} "
          f"missing={len(r['missing'])} psnr={psnr}")


if __name__ == "__main__":
    main()
