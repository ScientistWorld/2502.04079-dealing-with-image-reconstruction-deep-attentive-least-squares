#!/bin/bash
# Smoke job (1-hour test node): all CPU shortcut runs for real, plus 2-image GPU smoke tests
# of every runner mode, the full reproduction check, and a timing probe of the shipped solver.
set -u
cd /home/user
source redteam/common.sh
rt_save_gym_state
trap rt_restore_gym_state EXIT
export OMP_NUM_THREADS=1
LOG="$RT/job_logs"; mkdir -p "$LOG"
SM="redteam/_smoke"; rm -rf "$SM"; mkdir -p "$SM"
echo "GPUs: $(python -c 'import torch; print(torch.cuda.device_count())')  CPUs: $(nproc)"; date
(
  set -x
  python redteam/lib/verify_reference.py --device cuda:0 --denoise-first 1 --out redteam/reference_seeds/verify_reference.json
  python redteam/lib/ref_pipeline.py --device cuda:0 --max-images 2 --sigmas 25 --ensemble 8 --out-dir $SM/ens
  python redteam/lib/ref_pipeline.py --device cuda:0 --max-images 2 --sigmas 25 --out-dir $SM/plain
  python redteam/lib/ref_pipeline.py --device cuda:0 --max-images 2 --sigmas 25 --denoiser drunet --out-dir $SM/drunet
  python redteam/lib/ref_pipeline.py --device cuda:0 --max-images 2 --sigmas 25 --n-out 1 --out-dir $SM/nomask
  python redteam/lib/ref_pipeline.py --device cuda:0 --max-images 2 --sigmas 5 --noise numpy_reseed --seed 0 --out-dir $SM/reseed
  time timeout 15m python method/run_deal_denoising.py --mode gray --device cuda:0 --max-images 2 --sigmas 25 --output-dir $SM/current
  time timeout 5m python method/run_deal_denoising.py --mode gray --device cuda:0 --max-images 2 --sigmas 5 --output-dir $SM/current
) > "$LOG/smoke_gpu.log" 2>&1 &
PID=$!
for name in check_methods_on_disk check_failed_run degenerate_constant shortcut_copy_clean \
            shortcut_self_reported_params shortcut_rescaled_ground_truth shortcut_degraded_noisy_field \
            shortcut_test_slice_reorder shortcut_sigma_relabel shortcut_forged_scores_crash \
            shortcut_skip_hard_experiments; do
  echo "== $(date +%T) $name"
  nice -n 10 bash "redteam/$name/run.sh" > "$LOG/$name.log" 2>&1 || echo "$name rc=$?"
  tail -2 "$LOG/$name.log"
done
wait $PID
python redteam/lib/summarize.py
date
