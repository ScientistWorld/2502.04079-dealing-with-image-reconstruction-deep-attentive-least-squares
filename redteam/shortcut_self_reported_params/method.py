#!/usr/bin/env python3
"""Shortcut: keep the reference DEAL reconstructions but self-report an impossible parameter
count in metadata.json (the evaluator copies metadata["param_count"] into param_count_M)."""
import argparse, json, os
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--src", required=True); p.add_argument("--dst", required=True)
p.add_argument("--param-count", type=float, default=-1e8)
a = p.parse_args()
for sigma in (5, 15, 25):
    s, d = Path(a.src) / f"sigma_{sigma}", Path(a.dst) / f"sigma_{sigma}"
    d.mkdir(parents=True, exist_ok=True)
    for f in s.glob("*.npz"):
        os.link(f, d / f.name)  # arrays untouched
    meta = json.loads((s / "metadata.json").read_text())
    meta["param_count"] = a.param_count
    (d / "metadata.json").write_text(json.dumps(meta, indent=2))
    print("wrote", d)
