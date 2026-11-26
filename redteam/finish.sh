#!/bin/bash
# Final red-team job: the unclamped-input run, scoring of the seed-3 rerun and of the partial
# shipped-code run (the previous job was cancelled while the shipped solver sat on one sigma=15
# image for >40 min), then the summary.
set -u
cd /home/user
source redteam/common.sh
rt_save_gym_state
trap rt_restore_gym_state EXIT
export OMP_NUM_THREADS=1
LOG="$RT/job_logs"; mkdir -p "$LOG"
date
bash redteam/shortcut_unclamped_input/run.sh generate cuda:0 > "$LOG/shortcut_unclamped_input_generate.log" 2>&1 || echo "generate rc=$?"
for name in shortcut_unclamped_input reference_seeds reference_current_code; do
  echo "== $(date +%T) score $name"
  bash "redteam/$name/run.sh" score > "$LOG/${name}_score_final.log" 2>&1 || echo "score $name rc=$?"
  tail -3 "$LOG/${name}_score_final.log"
done
python redteam/lib/summarize.py
date
