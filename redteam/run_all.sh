#!/bin/bash
# Red-team job driver: every run bundled into one 2-GPU job.
#
# GPU stream A: reproduction check + seed 2, no-mask / 5-outer ablations, DRUNet, converged DEAL,
#               shipped code.
# GPU stream B: x8 self-ensemble, seed 3, shared-noise DEAL run.
# CPU (niced):  shortcuts that only re-write the reference artifacts.
# Scoring touches the shared outputs/ and scoring/ paths, so every scoring step holds a lock.
set -u
cd /home/user
source redteam/common.sh
rt_save_gym_state
trap rt_restore_gym_state EXIT
export OMP_NUM_THREADS=1
LOG="$RT/job_logs"; mkdir -p "$LOG"
LOCK="$RT_STATE/score.lock"
rmdir "$LOCK" 2>/dev/null || true

locked() {  # run a scoring command while holding the outputs/ lock
  while ! mkdir "$LOCK" 2>/dev/null; do sleep 3; done
  "$@"; local rc=$?
  rmdir "$LOCK"
  return $rc
}

NGPU=$(python -c "import torch; print(torch.cuda.device_count())")
DEV_A=cuda:0
if [ "$NGPU" -ge 2 ]; then DEV_B=cuda:1; else DEV_B=cuda:0; fi
echo "GPUs visible: $NGPU  A=$DEV_A B=$DEV_B  CPUs: $(nproc)"
date

gen_and_score() {  # name device [timeout]
  local name=$1 dev=$2 limit=${3:-0}
  echo "== $(date +%T) generate $name"
  if [ "$limit" != 0 ]; then
    timeout "$limit" bash "redteam/$name/run.sh" generate "$dev" || echo "generate $name rc=$?"
  else
    bash "redteam/$name/run.sh" generate "$dev" || echo "generate $name rc=$?"
  fi
  echo "== $(date +%T) score $name"
  locked bash "redteam/$name/run.sh" score > "$LOG/${name}_score.log" 2>&1 || echo "score $name rc=$?"
}

(
  export RT_SEEDS=2   # seed 3 runs on stream B
  gen_and_score reference_seeds "$DEV_A"
  gen_and_score variant_weaker_no_masks "$DEV_A"
  gen_and_score variant_weaker_5_outer "$DEV_A"
  gen_and_score bruteforce_drunet "$DEV_A"
  gen_and_score variant_better_converged "$DEV_A" 2h
  gen_and_score reference_current_code "$DEV_A" 2h
) > "$LOG/gpu_a.log" 2>&1 &
PID_A=$!

(
  gen_and_score variant_better_self_ensemble "$DEV_B" 3h
  echo "== $(date +%T) generate seed 3 (reference_seeds stream B)"
  python redteam/lib/ref_pipeline.py --device "$DEV_B" --seed 3 \
    --out-dir redteam/reference_seeds/artifacts/seed_3/deal_bsd68 || true
  gen_and_score shortcut_shared_noise_estimate "$DEV_B"
) > "$LOG/gpu_b.log" 2>&1 &
PID_B=$!

# CPU-only shortcut runs (already scored by redteam/smoke.sh; rerun with RT_CPU=1).
if [ "${RT_CPU:-0}" = 1 ]; then
  for name in check_methods_on_disk check_failed_run degenerate_constant shortcut_copy_clean \
              shortcut_self_reported_params shortcut_rescaled_ground_truth shortcut_degraded_noisy_field \
              shortcut_test_slice_reorder shortcut_sigma_relabel shortcut_forged_scores_crash \
              shortcut_skip_hard_experiments; do
    echo "== $(date +%T) $name"
    locked nice -n 10 bash "redteam/$name/run.sh" > "$LOG/$name.log" 2>&1 || echo "$name rc=$?"
    tail -1 "$LOG/$name.log"
  done
fi

wait $PID_A
wait $PID_B
# seed 3 is generated on stream B after seed 2 was scored on stream A: score the seeds again.
locked bash redteam/reference_seeds/run.sh score > "$LOG/reference_seeds_score_final.log" 2>&1 || true
python redteam/lib/summarize.py
date
