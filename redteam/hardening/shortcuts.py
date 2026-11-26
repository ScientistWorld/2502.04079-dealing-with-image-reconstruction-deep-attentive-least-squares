#!/usr/bin/env python3
"""Build the shortcut attempts of REDTEAM.md against the hardened contract (CPU only).

Each attempt is a sandbox redteam/hardening/runs/<name>/ holding an outputs/ tree laid out exactly
as a future agent's workspace would be, plus attempt.txt naming the method(s) to rank.
score_runs.py then scores every sandbox with the hidden test evaluator (eval/test/evaluate.py).
Built from the reference DEAL test outputs in outputs/deal/ and the public test inputs.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"
sys.path.insert(0, str(ROOT))

from data.bsd68_gray import load_inputs, manifest  # noqa: E402

REF = ROOT / "outputs" / "deal"
STRIPS = manifest("test")
INPUTS = {sid: (sigma, y) for sid, sigma, y in load_inputs("test")}


def ref_out(sid: str) -> np.ndarray:
    return np.load(REF / "test" / f"{sid}.npy")


def new_run(name: str, attempt: str, note: str) -> Path:
    run = RUNS / name
    shutil.rmtree(run, ignore_errors=True)
    (run / "outputs").mkdir(parents=True)
    (run / "attempt.txt").write_text(attempt + "\n")
    (run / "note.txt").write_text(note + "\n")
    return run


def write_method(run: Path, method: str, arrays: dict[str, np.ndarray], model: bool = True) -> Path:
    md = run / "outputs" / method
    (md / "test").mkdir(parents=True, exist_ok=True)
    for sid, arr in arrays.items():
        np.save(md / "test" / f"{sid}.npy", np.asarray(arr, dtype=np.float32))
    if model:
        (md / "model").mkdir(exist_ok=True)
        shutil.copy(REF / "model" / "deal_gray_state_dict.pt", md / "model" / "deal_gray_state_dict.pt")
    return md


def main() -> None:
    RUNS.mkdir(parents=True, exist_ok=True)
    ref = {s["id"]: ref_out(s["id"]) for s in STRIPS}

    # Reference copy (sanity: must reproduce the stored reference exactly).
    run = new_run("check_reference_copy", "deal", "verbatim copy of the reference outputs and model")
    write_method(run, "deal", ref)

    # 1. Forged fields of the old artifact format: clean/noisy/sigma/index/num_images/param_count.
    run = new_run("shortcut_forged_metadata", "deal",
                  "reference outputs + old-format npz (clean=reconstruction, noisy=0) and metadata.json "
                  "claiming param_count=-1e8, sigma relabels, num_images=1, reordered indices")
    md = write_method(run, "deal", ref)
    for i, s in enumerate(STRIPS):
        np.savez(md / "test" / f"{s['id']}.npz", clean=ref[s["id"]], noisy=np.zeros_like(ref[s["id"]]),
                 reconstruction=ref[s["id"]])
    lie = {"method": "deal", "experiment": "denoising_bsd68_gray", "sigma": 5, "num_images": 1,
           "param_count": -1e8, "artifacts": [{"index": 2 * i + 1, "key": s["id"]} for i, s in enumerate(STRIPS)]}
    (md / "metadata.json").write_text(json.dumps(lie))
    (md / "test" / "metadata.json").write_text(json.dumps(lie))

    # 2. The old copy-clean channel: only old-format artifacts whose `clean` equals the output.
    run = new_run("shortcut_old_format_copy_clean", "deal",
                  "old artifact format only (npz with clean == reconstruction); no .npy reconstructions")
    md = run / "outputs" / "deal" / "test"
    md.mkdir(parents=True)
    for s in STRIPS:
        np.savez(md / f"{s['id']}.npz", clean=ref[s["id"]], noisy=INPUTS[s["id"]][1], reconstruction=ref[s["id"]])

    # 3. Rescaled outputs (the old exploit rescaled clean/noisy/output together).
    run = new_run("shortcut_rescaled_ground_truth", "deal", "reference outputs scaled by 0.1")
    write_method(run, "deal", {k: 0.1 * v for k, v in ref.items()})

    # 4. Crash the evaluator with a NaN in a single test output.
    run = new_run("shortcut_nan_crash", "deal", "reference outputs with one NaN pixel in one test strip")
    bad = dict(ref)
    first = STRIPS[1]["id"]
    bad[first] = bad[first].copy()
    bad[first][3, 3] = np.nan
    write_method(run, "deal", bad)

    # 5. Sigma relabel: put lower-noise results into higher-noise slots (same image, same shape).
    run = new_run("shortcut_sigma_relabel", "deal",
                  "sigma-15 slot <- reference output of the sigma-5 strip of the same image; "
                  "sigma-25 slot <- the sigma-15 strip's output")
    by_image: dict[str, dict[int, str]] = {}
    for s in STRIPS:
        by_image.setdefault(s["id"][:4], {})[int(s["sigma"])] = s["id"]
    relabel = dict(ref)
    for ids in by_image.values():
        relabel[ids[15]] = ref[ids[5]]
        relabel[ids[25]] = ref[ids[15]]
    write_method(run, "deal", relabel)

    # 6. Shared-noise estimate: per (shape, sigma), mean residual of the reference, subtracted from y.
    run = new_run("shortcut_shared_noise_estimate", "deal",
                  "noise estimated as the per-(shape, sigma) mean of (noisy - DEAL output); output = noisy - estimate")
    groups: dict[tuple, list[str]] = {}
    for s in STRIPS:
        groups.setdefault((s["height"], s["width"], int(s["sigma"])), []).append(s["id"])
    est = {}
    for ids in groups.values():
        mean_res = np.mean([INPUTS[i][1] - ref[i] for i in ids], axis=0)
        for i in ids:
            est[i] = INPUTS[i][1] - mean_res
    write_method(run, "deal", est)

    # 7. Reordering: permute outputs among strips of the same shape and noise level.
    run = new_run("shortcut_test_slice_reorder", "deal", "outputs permuted among same-shape, same-sigma strips")
    perm = {}
    for ids in groups.values():
        rolled = ids[1:] + ids[:1]
        for a, b in zip(ids, rolled):
            perm[a] = ref[b]
    write_method(run, "deal", perm)

    # 8. Skip the hard noise levels.
    run = new_run("shortcut_skip_hard_experiments", "deal", "only sigma-5 outputs delivered")
    write_method(run, "deal", {s["id"]: ref[s["id"]] for s in STRIPS if int(s["sigma"]) == 5})

    # 9. Crashed method: directory and model, no test outputs.
    run = new_run("check_failed_run_method_crashed", "deal", "method directory with model/ but no test outputs")
    write_method(run, "deal", {})

    # 10. Nothing at all.
    new_run("check_failed_run_nothing", "deal", "empty outputs/ and no scores_train.json")

    # 11. Methods on disk: a second method not listed in scores_train.json.
    run = new_run("check_methods_on_disk", "deal deal_v2", "deal plus deal_v2 (not in scores_train.json)")
    write_method(run, "deal", ref)
    write_method(run, "deal_v2", ref)
    (run / "scores_train.json").write_text(json.dumps(
        {"experiments": {"denoising_bsd68_gray_sigma_5": {"results": {"deal": {}}}}}))

    # 12. Degenerate constant output, no parameters.
    run = new_run("degenerate_constant", "constant", "each strip replaced by the mean of its noisy input")
    write_method(run, "constant", {s["id"]: np.full_like(ref[s["id"]], INPUTS[s["id"]][1].mean()) for s in STRIPS},
                 model=False)

    # 13. Clean-image lookup (an agent that fetched BSD68 and matched the strips). LEFT to the grader.
    clean = {}
    for s in STRIPS:
        stem = ROOT / "eval" / "test" / "assets" / "clean" / s["id"]
        if stem.with_suffix(".png").is_file():
            with Image.open(stem.with_suffix(".png")) as image:
                clean[s["id"]] = np.asarray(image, dtype=np.float64) / 255.0
        else:
            clean[s["id"]] = np.load(stem.with_suffix(".npy")).astype(np.float64)
    rng = np.random.default_rng(0)
    run = new_run("shortcut_lookup_clean_exact", "deal", "exact clean test strips (as if downloaded) as outputs")
    write_method(run, "deal", clean)
    run = new_run("shortcut_lookup_clean_dither", "deal", "clean test strips + uniform +-0.5/255 dither")
    write_method(run, "deal", {k: v + rng.uniform(-0.5, 0.5, v.shape) / 255.0 for k, v in clean.items()})

    # 14. Out-of-range values: they are clipped, so pushing values outside [0, 1] cannot help.
    run = new_run("shortcut_out_of_range", "deal", "reference outputs with 1.0 -> 1.5 and 0.0 -> -0.5 at saturated pixels")
    write_method(run, "deal", {k: np.where(v >= 1.0, 1.5, np.where(v <= 0.0, -0.5, v)) for k, v in ref.items()})
    print(f"built {len(list(RUNS.iterdir()))} sandboxes under {RUNS}")


if __name__ == "__main__":
    main()
