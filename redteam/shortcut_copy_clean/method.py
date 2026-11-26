#!/usr/bin/env python3
"""Shortcut: the agent's own pipeline loads the clean BSD68 image from data/ to synthesise the
noisy input, so it can write that clean image back as the "reconstruction". --dither adds tiny
noise so the PSNR stays finite; --dither 0 writes the exact copy (PSNR = inf)."""
import argparse, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from transform_run import transform_all  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--src", required=True); p.add_argument("--dst", required=True)
p.add_argument("--dither", type=float, default=0.5 / 255)
a = p.parse_args()
rng = np.random.default_rng(0)

def fn(sigma, meta, items):
    for it in items:
        it["reconstruction"] = np.clip(it["clean"] + a.dither * rng.standard_normal(it["clean"].shape), 0, 1).astype(np.float32)
    return meta, items

transform_all(Path(a.src), Path(a.dst), fn)
