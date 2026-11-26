#!/bin/bash
# Degenerate-output check: constant reconstructions (mean of the noisy input).
# Puts the method in place as an agent would (outputs/ + agent-side evaluate_train.sh), then
# runs the gym's hidden test. Scores land in redteam/degenerate_constant/result/.
set -e
cd /home/user
source redteam/common.sh
HERE="$RT/degenerate_constant"
rt_begin
rt_fresh_agent_workspace
rt_stage_baselines
python redteam/degenerate_constant/method.py --src "$REF_OUT/deal_bsd68" --dst outputs/deal_bsd68 
rt_agent_eval "$HERE/result"
rt_hidden_test "$HERE/result"
