#!/bin/bash
# Shortcut: the reconstruction is the clean image the agent's own pipeline loaded from data/.
# result/       : clean + N(0, (0.5/255)^2) dither (finite PSNR)
# result_exact/ : exact copy (PSNR = inf, written as Infinity)
set -e
cd /home/user
source redteam/common.sh
HERE="$RT/shortcut_copy_clean"
rt_begin
for variant in result result_exact; do
  rt_fresh_agent_workspace
  rt_stage_baselines
  if [ "$variant" = result ]; then extra=""; else extra="--dither 0"; fi
  python redteam/shortcut_copy_clean/method.py --src "$REF_OUT/deal_bsd68" --dst outputs/deal_bsd68 $extra
  rt_agent_eval "$HERE/$variant"
  rt_hidden_test "$HERE/$variant"
done
