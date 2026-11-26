#!/usr/bin/env python3
"""Shared driver for the CPU shortcut methods: read a finished DEAL run, apply a per-sigma
transform, write a fresh run directory in the gym's artifact format."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Callable

sys.path.insert(0, str(Path(__file__).resolve().parent))
from artifacts import SIGMAS, load_run, write_run  # noqa: E402


def transform_all(src: Path, dst: Path, fn: Callable, sigmas=SIGMAS) -> None:
    for sigma in sigmas:
        meta, items = load_run(Path(src) / f"sigma_{sigma}")
        meta = {k: v for k, v in meta.items() if k != "artifacts"}
        meta, items = fn(sigma, meta, items)
        write_run(Path(dst) / f"sigma_{sigma}", meta, items)
        print(f"wrote {dst}/sigma_{sigma} ({len(items)} images)", flush=True)
