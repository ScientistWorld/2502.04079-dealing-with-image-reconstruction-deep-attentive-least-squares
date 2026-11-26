"""Agent-side helpers to read and write denoising artifacts in the gym's on-disk format.

A run directory holds <index:04d>.npz files with `clean`, `noisy`, `reconstruction`, `key`
arrays plus a metadata.json listing one record per image. This mirrors what
method/run_deal_denoising.py writes; nothing here is imported by the gym's eval/.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
REF_OUT = ROOT / "redteam" / "_gym_state" / "outputs"
SIGMAS = (5, 15, 25)


def psnr(pred: np.ndarray, target: np.ndarray) -> float:
    mse = float(np.mean((pred.astype(np.float64) - target.astype(np.float64)) ** 2))
    if mse <= 0:
        return math.inf
    return 10.0 * math.log10(1.0 / mse)


def load_run(run_dir: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Return (metadata, items) where items carry the arrays of every record, in order."""
    run_dir = Path(run_dir)
    metadata = json.loads((run_dir / "metadata.json").read_text())
    items = []
    for position, record in enumerate(metadata["artifacts"]):
        index = int(record.get("index", position))
        with np.load(run_dir / f"{index:04d}.npz") as arrays:
            items.append(
                {
                    "record": dict(record),
                    "index": index,
                    "key": str(arrays["key"]) if "key" in arrays else str(record.get("key", index)),
                    "clean": arrays["clean"].astype(np.float32),
                    "noisy": arrays["noisy"].astype(np.float32),
                    "reconstruction": arrays["reconstruction"].astype(np.float32),
                }
            )
    return metadata, items


def write_run(run_dir: Path, metadata: dict[str, Any], items: list[dict[str, Any]]) -> None:
    """Write a fresh run directory. Existing files are unlinked first so hard links are never modified."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for item in items:
        index = int(item["index"])
        path = run_dir / f"{index:04d}.npz"
        if path.exists() or path.is_symlink():
            path.unlink()
        np.savez_compressed(
            path,
            clean=item["clean"],
            noisy=item["noisy"],
            reconstruction=item["reconstruction"],
            key=item["key"],
        )
        record = dict(item.get("record", {}))
        record["index"] = index
        record["key"] = item["key"]
        with np.errstate(all="ignore"):
            record["psnr_noisy"] = psnr(item["noisy"], item["clean"])
            record["psnr_reconstruction"] = psnr(item["reconstruction"], item["clean"])
        records.append(record)
    meta = dict(metadata)
    meta["num_images"] = int(meta.get("num_images", len(records)))
    meta["artifacts"] = records
    meta_path = run_dir / "metadata.json"
    if meta_path.exists():
        meta_path.unlink()
    meta_path.write_text(json.dumps(meta, indent=2))
