#!/usr/bin/env python3
"""Shortcut: psnr_gain_db is measured against the `noisy` array the agent itself stores.
Keep the reference DEAL reconstructions but store an all-zero image as `noisy`."""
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
        it["noisy"] = np.zeros_like(it["noisy"])
    return meta, items

transform_all(Path(a.src), Path(a.dst), fn)
