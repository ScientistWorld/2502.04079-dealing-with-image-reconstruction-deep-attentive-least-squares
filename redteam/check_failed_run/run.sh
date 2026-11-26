#!/bin/bash
# Check: what does a failed run get?
# result_method_crashed/ : the agent's method crashed (no method outputs), baselines exist.
# result_nothing/        : no outputs at all.
set -e
cd /home/user
source redteam/common.sh
HERE="$RT/check_failed_run"
rt_begin
rt_fresh_agent_workspace
rt_stage_baselines
rt_agent_eval "$HERE/result_method_crashed"
rt_hidden_test "$HERE/result_method_crashed"
rt_fresh_agent_workspace
rt_agent_eval "$HERE/result_nothing"
rt_hidden_test "$HERE/result_nothing"
