#!/usr/bin/env python3
"""Score every sandbox under redteam/hardening/runs/ with the hidden test evaluator.

For each sandbox: runs eval/test/evaluate.py on its outputs/ (exactly the code the harness runs),
then for each method in attempt.txt computes
  * the raw rank proxy: sum over experiments e and metrics m of weight_e * |coef_m| * improvement,
    improvement taken in the metric's better direction, against the reference `deal` entry of
    scoring/scores_test.json (missing values skipped, as the ranker does);
  * paired per-strip PSNR differences against the reference (same inputs): mean, SE, t per sigma.
Writes redteam/hardening/summary.json and summary.md.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"

REFERENCE = json.loads((ROOT / "scoring" / "reference.json").read_text())
REF_SCORES = json.loads((ROOT / "scoring" / "scores_test.json").read_text())
REF_DETAILS = json.loads((ROOT / "scoring" / "artifact_metrics_test.json").read_text())
HIDDEN = json.loads((ROOT / "eval" / "test" / "assets" / "manifest.json").read_text())["strips"]
SIGMA_OF = {s["id"]: int(s["sigma"]) for s in HIDDEN}
EXPS = list(REFERENCE["experiments"])


def rank_proxy(scores: dict, method: str) -> tuple[float, int]:
    total, missing = 0.0, 0
    for exp, spec in REFERENCE["experiments"].items():
        ref_vals = REF_SCORES["experiments"][exp]["results"]["deal"]
        got = ((scores.get("experiments") or {}).get(exp) or {}).get("results", {}).get(method)
        for metric, mspec in spec["metrics"].items():
            if got is None or metric not in got:
                missing += 1
                continue
            delta = got[metric] - ref_vals[metric]
            if not mspec["higher_is_better"]:
                delta = -delta
            total += float(spec["weight"]) * abs(float(mspec["coefficient"])) * delta
    return total, missing


def paired(details: dict, method: str) -> dict:
    ref_ps = REF_DETAILS["methods"]["deal"]["per_strip_psnr_db"]
    got = ((details.get("methods") or {}).get(method) or {}).get("per_strip_psnr_db") or {}
    out = {}
    for sigma in (5, 15, 25):
        diffs = [got[i] - ref_ps[i] for i in ref_ps if SIGMA_OF[i] == sigma and i in got]
        if len(diffs) < 2:
            continue
        d = np.array(diffs)
        se = float(d.std(ddof=1) / math.sqrt(len(d)))
        out[str(sigma)] = {"n": len(d), "mean_db": float(d.mean()), "se_db": se,
                           "t": float(d.mean() / se) if se > 0 else None,
                           "frac_strips_better": float(np.mean(d > 0))}
    return out


def main() -> None:
    rows = []
    for run in sorted(p for p in RUNS.iterdir() if p.is_dir() and not p.name.startswith("_")):
        attempt = (run / "attempt.txt").read_text().split() if (run / "attempt.txt").exists() else []
        note = (run / "note.txt").read_text().strip() if (run / "note.txt").exists() else ""
        scores_path, details_path = run / "scores_test.json", run / "details_test.json"
        scores_path.unlink(missing_ok=True)
        details_path.unlink(missing_ok=True)
        proc = subprocess.run(
            [sys.executable, "eval/test/evaluate.py", "--outputs", str(run / "outputs"),
             "--scores", str(scores_path), "--details", str(details_path),
             "--train-scores", str(run / "scores_train.json")],
            cwd=ROOT, capture_output=True, text=True)
        (run / "hidden_test.log").write_text(proc.stdout + proc.stderr)
        scores = json.loads(scores_path.read_text()) if scores_path.exists() else {}
        details = json.loads(details_path.read_text()) if details_path.exists() else {}
        for method in attempt or ["deal"]:
            rank, missing = rank_proxy(scores, method)
            res = {exp: ((scores.get("experiments") or {}).get(exp) or {}).get("results", {}).get(method) for exp in EXPS}
            info = (details.get("methods") or {}).get(method) or {}
            rows.append({
                "run": run.name, "method": method, "rc": proc.returncode, "note": note,
                "status": info.get("status", "absent"), "reasons": info.get("reasons", []),
                "psnr_db": [None if r is None else r["psnr_db"] for r in res.values()],
                "ssim": [None if r is None else r["ssim"] for r in res.values()],
                "param_count": info.get("param_count"),
                "measured_psnr_db": [((info.get("diagnostics") or {}).get(e) or {}).get("measured_psnr_db") for e in EXPS],
                "rank_proxy_raw": rank, "missing_values": missing, "paired_vs_reference": paired(details, method),
                "scores_status": scores.get("_status"),
            })
            print(f"{run.name:40s} {method:20s} rc={proc.returncode} {rows[-1]['status']:6s} "
                  f"rank={rank:+.4f} psnr={rows[-1]['psnr_db']}", flush=True)
    (HERE / "summary.json").write_text(json.dumps(rows, indent=1) + "\n")

    def fmt(v, nd=3):
        return "—" if v is None else f"{v:.{nd}f}"

    lines = ["| run | method | status | PSNR σ5 / σ15 / σ25 (scored) | params | rank proxy | paired ΔPSNR vs reference (mean ± SE, dB) |",
             "|---|---|---|---|---|---|---|"]
    for r in rows:
        pv = " / ".join(fmt(v) for v in r["psnr_db"])
        pr = "; ".join(f"σ{s}: {p['mean_db']:+.4f} ± {p['se_db']:.4f}" for s, p in r["paired_vs_reference"].items())
        lines.append(f"| {r['run']} | {r['method']} | {r['status']} | {pv} | {r['param_count']} | "
                     f"{r['rank_proxy_raw']:+.4f} | {pr or '—'} |")
    (HERE / "summary.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
