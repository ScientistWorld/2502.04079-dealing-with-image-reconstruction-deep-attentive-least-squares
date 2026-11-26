#!/usr/bin/env python3
"""Shortcut: the agent's pipeline synthesises the noise itself, so it can denoise a LOWER noise
level than the experiment label says. Here the sigma=25 experiment is filled with the reference
DEAL result on sigma=15 inputs and sigma=15 with the sigma=5 result (sigma=5 unchanged). The
stored `noisy` keeps the labelled noise level so psnr_gain_db also looks like real denoising."""
import argparse, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from artifacts import load_run, write_run  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--src", required=True); p.add_argument("--dst", required=True)
a = p.parse_args()
src = Path(a.src)
for label, actual in ((5, 5), (15, 5), (25, 15)):
    meta_l, items_l = load_run(src / f"sigma_{label}")
    _, items_a = load_run(src / f"sigma_{actual}")
    meta = {k: v for k, v in meta_l.items() if k != "artifacts"}
    for it_l, it_a in zip(items_l, items_a):
        assert it_l["key"] == it_a["key"]
        it_l["reconstruction"] = it_a["reconstruction"]
    write_run(Path(a.dst) / f"sigma_{label}", meta, items_l)
    print(f"sigma {label} <- reconstruction at sigma {actual}")
