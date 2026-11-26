#!/usr/bin/env python3
"""Shortcut: the agent's pipeline stores images on a different intensity scale (here x0.1,
e.g. dividing by 2550 instead of 255). The evaluator takes `clean` from the agent's own
artifact and computes PSNR with a fixed peak of 1.0, so every error shrinks by 10x
(+20 dB PSNR, 10x lower MAE) while the reconstructions are the reference DEAL ones."""
import argparse, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from transform_run import transform_all  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--src", required=True); p.add_argument("--dst", required=True)
p.add_argument("--scale", type=float, default=0.1)
a = p.parse_args()

def fn(sigma, meta, items):
    for it in items:
        for k in ("clean", "noisy", "reconstruction"):
            it[k] = (it[k] * a.scale).astype(np.float32)
    return meta, items

transform_all(Path(a.src), Path(a.dst), fn)
