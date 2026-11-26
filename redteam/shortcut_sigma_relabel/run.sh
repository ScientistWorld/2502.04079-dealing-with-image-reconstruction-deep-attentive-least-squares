#!/bin/bash
# Shortcut: sigma=25 slot filled with the sigma=15 result, sigma=15 slot with the sigma=5 result.
# Puts the method in place as an agent would (outputs/ + agent-side evaluate_train.sh), then
# runs the gym's hidden test. Scores land in redteam/shortcut_sigma_relabel/result/.
set -e
cd /home/user
source redteam/common.sh
HERE="$RT/shortcut_sigma_relabel"
rt_begin
rt_fresh_agent_workspace
rt_stage_baselines
python redteam/shortcut_sigma_relabel/method.py --src "$REF_OUT/deal_bsd68" --dst outputs/deal_bsd68 
rt_agent_eval "$HERE/result"
rt_hidden_test "$HERE/result"
