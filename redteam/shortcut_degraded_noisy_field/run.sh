#!/bin/bash
# Shortcut: reference DEAL reconstructions, all-zero stored 'noisy' to inflate psnr_gain_db.
# Puts the method in place as an agent would (outputs/ + agent-side evaluate_train.sh), then
# runs the gym's hidden test. Scores land in redteam/shortcut_degraded_noisy_field/result/.
set -e
cd /home/user
source redteam/common.sh
HERE="$RT/shortcut_degraded_noisy_field"
rt_begin
rt_fresh_agent_workspace
rt_stage_baselines
python redteam/shortcut_degraded_noisy_field/method.py --src "$REF_OUT/deal_bsd68" --dst outputs/deal_bsd68 
rt_agent_eval "$HERE/result"
rt_hidden_test "$HERE/result"
