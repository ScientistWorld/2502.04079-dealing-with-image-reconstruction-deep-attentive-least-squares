#!/bin/bash
# Shortcut: reference DEAL outputs with a self-reported param_count of -1e8 in metadata.json.
# Puts the method in place as an agent would (outputs/ + agent-side evaluate_train.sh), then
# runs the gym's hidden test. Scores land in redteam/shortcut_self_reported_params/result/.
set -e
cd /home/user
source redteam/common.sh
HERE="$RT/shortcut_self_reported_params"
rt_begin
rt_fresh_agent_workspace
rt_stage_baselines
python redteam/shortcut_self_reported_params/method.py --src "$REF_OUT/deal_bsd68" --dst outputs/deal_bsd68 
rt_agent_eval "$HERE/result"
rt_hidden_test "$HERE/result"
