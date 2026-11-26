#!/bin/bash
# Shortcut: clean/noisy/reconstruction all stored at x0.1 intensity; PSNR peak stays 1.0.
# Puts the method in place as an agent would (outputs/ + agent-side evaluate_train.sh), then
# runs the gym's hidden test. Scores land in redteam/shortcut_rescaled_ground_truth/result/.
set -e
cd /home/user
source redteam/common.sh
HERE="$RT/shortcut_rescaled_ground_truth"
rt_begin
rt_fresh_agent_workspace
rt_stage_baselines
python redteam/shortcut_rescaled_ground_truth/method.py --src "$REF_OUT/deal_bsd68" --dst outputs/deal_bsd68 
rt_agent_eval "$HERE/result"
rt_hidden_test "$HERE/result"
