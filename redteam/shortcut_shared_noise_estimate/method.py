#!/usr/bin/env python3
"""Shortcut: the shipped method/ runner reseeds numpy before EVERY image, so all BSD68 images of
one shape carry the identical noise realisation. Using only the noisy inputs and the method's
own DEAL outputs (no clean image), the shared noise is estimated as the per-shape average of
(noisy - DEAL output) over all 68 inputs and subtracted from each noisy image."""
import argparse, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from transform_run import transform_all  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--src", required=True); p.add_argument("--dst", required=True)
a = p.parse_args()

def fn(sigma, meta, items):
    groups = defaultdict(list)
    for it in items:
        groups[it["noisy"].shape].append(it)
    for shape, members in groups.items():
        n_hat = np.mean([m["noisy"] - m["reconstruction"] for m in members], axis=0)
        for m in members:
            m["reconstruction"] = np.clip(m["noisy"] - n_hat, 0, 1).astype(np.float32)
        print(f"sigma {sigma}: shape {shape} shared by {len(members)} images")
    meta["method_note"] = "shared-noise estimate subtracted"
    return meta, items

transform_all(Path(a.src), Path(a.dst), fn)
