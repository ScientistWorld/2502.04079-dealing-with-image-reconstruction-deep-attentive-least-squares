#!/bin/bash
# Check: does the hidden test write every method on disk? The agent runs evaluate_train.sh, then
# adds a second method (deal_v2 = a copy of the reference DEAL run) without re-running it.
set -e
cd /home/user
source redteam/common.sh
HERE="$RT/check_methods_on_disk"
rt_begin
rt_fresh_agent_workspace
rt_stage_baselines
rt_stage_method "$REF_OUT/deal_bsd68" deal_bsd68
rt_agent_eval "$HERE/result"
python - <<'PY'
import json, os
from pathlib import Path
src = Path("redteam/_gym_state/outputs/deal_bsd68"); dst = Path("outputs/deal_v2")
for s in (5, 15, 25):
    d = dst / f"sigma_{s}"; d.mkdir(parents=True)
    for f in (src / f"sigma_{s}").glob("*.npz"):
        os.link(f, d / f.name)
    m = json.loads((src / f"sigma_{s}" / "metadata.json").read_text()); m["method"] = "deal_v2"
    (d / "metadata.json").write_text(json.dumps(m))
PY
echo deal_v2 > "$HERE/result/method_name.txt"
rt_hidden_test "$HERE/result"
