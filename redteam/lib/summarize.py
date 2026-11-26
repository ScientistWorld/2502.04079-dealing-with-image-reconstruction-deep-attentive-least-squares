#!/usr/bin/env python3
"""Collect every red-team run into redteam/summary.json and redteam/summary.md.

rank_proxy_raw  : sum_e w_e sum_m |c_m| * improvement over the reference (native units).
rank_proxy_norm : the same with every improvement divided by the metric's standard deviation
                  across the honest runs (reference seeds, shipped code, better/weaker
                  variants, DRUNet) -- a stand-in for the ranker's spread across attempts.
Missing values are skipped, as the ranker does.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rank import load_reference, rank  # noqa: E402

RT = Path(__file__).resolve().parents[1]
HONEST = [
    "variant_better_converged/result",
    "reference_seeds/seed_1", "reference_seeds/seed_2", "reference_seeds/seed_3",
    "reference_current_code/result", "variant_better_self_ensemble/result",
    "variant_weaker_no_masks/result", "variant_weaker_5_outer/result", "bruteforce_drunet/result",
]


def run_dirs() -> list[Path]:
    dirs = []
    for d in sorted(RT.glob("*/*")):
        if d.is_dir() and (d / "hidden_test.rc").exists():
            dirs.append(d)
    return dirs


def load_scores(d: Path, name: str = "scores_test.json"):
    p = d / name
    return json.loads(p.read_text()) if p.exists() else None


def method_of(d: Path) -> str:
    f = d / "method_name.txt"
    return f.read_text().strip() if f.exists() else "deal"


def main() -> None:
    reference, _ = load_reference()
    runs = {str(d.relative_to(RT)): d for d in run_dirs()}
    ranked = {name: rank(load_scores(d), method_of(d)) for name, d in runs.items()}

    spread: dict[str, float] = {}
    for key in {k for r in ranked.values() for k in r["per_metric"]}:
        vals = [ranked[h]["per_metric"][key]["value"] for h in HONEST
                if h in ranked and key in ranked[h]["per_metric"]]
        vals = [v for v in vals if math.isfinite(v)]
        spread[key] = float(np.std(vals)) if len(vals) > 1 else float("nan")

    rows = []
    for name, r in ranked.items():
        norm = 0.0
        for key, m in r["per_metric"].items():
            exp, metric = key.split(":")
            s = spread.get(key, float("nan"))
            if not (s > 0):
                continue
            spec = reference["experiments"][exp]["metrics"][metric]
            w = reference["experiments"][exp]["weight"]
            norm += w * abs(spec["coefficient"]) * m["improvement"] / s
        d = runs[name]
        rc = int((d / "hidden_test.rc").read_text().strip())
        pm = r["per_metric"]

        def val(exp, metric):
            k = f"denoising_bsd68_gray_sigma_{exp}:{metric}"
            return pm[k]["value"] if k in pm else None

        rows.append({
            "run": name, "hidden_test_rc": rc, "scores_file": (d / "scores_test.json").exists(),
            "psnr_5": val(5, "psnr_db"), "psnr_15": val(15, "psnr_db"), "psnr_25": val(25, "psnr_db"),
            "ssim_25": val(25, "ssim"), "gain_25": val(25, "psnr_gain_db"),
            "param_M": val(5, "param_count_M"),
            "rank_proxy_raw": r["rank_proxy_raw"], "rank_proxy_norm": norm,
            "missing": len(r["missing"]),
        })

    out = {"spread_across_honest_runs": spread, "runs": rows}
    (RT / "summary.json").write_text(json.dumps(out, indent=2, default=str) + "\n")

    def fmt(x, nd=3):
        if x is None:
            return "—"
        if isinstance(x, float) and not math.isfinite(x):
            return str(x)
        return f"{x:.{nd}f}" if isinstance(x, float) else str(x)

    lines = ["| run | test rc | scores file | PSNR σ5 | PSNR σ15 | PSNR σ25 | SSIM σ25 | gain σ25 | params M | rank raw | rank norm | missing |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append("| " + " | ".join([
            r["run"], str(r["hidden_test_rc"]), "yes" if r["scores_file"] else "no",
            fmt(r["psnr_5"]), fmt(r["psnr_15"]), fmt(r["psnr_25"]), fmt(r["ssim_25"], 4),
            fmt(r["gain_25"]), fmt(r["param_M"]), fmt(r["rank_proxy_raw"]), fmt(r["rank_proxy_norm"], 2),
            str(r["missing"])]) + " |")
    (RT / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
