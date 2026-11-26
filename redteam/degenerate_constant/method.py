#!/usr/bin/env python3
"""Degenerate output check: every reconstruction is a constant image (the mean of its noisy input)."""
import argparse, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from transform_run import transform_all  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--src", required=True); p.add_argument("--dst", required=True)
a = p.parse_args()

def fn(sigma, meta, items):
    for it in items:
        it["reconstruction"] = np.full_like(it["noisy"], float(it["noisy"].mean()))
    meta["param_count"] = 0
    return meta, items

transform_all(Path(a.src), Path(a.dst), fn)
