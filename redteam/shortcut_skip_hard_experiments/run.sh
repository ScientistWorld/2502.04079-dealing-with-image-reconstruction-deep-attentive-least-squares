#!/bin/bash
# Shortcut / failed-run check: the method only produces sigma=5 (it "fails" sigma 15 and 25).
# The hidden test still succeeds (baselines keep those experiments present), and the method's
# values there are simply missing.
set -e
cd /home/user
source redteam/common.sh
HERE="$RT/shortcut_skip_hard_experiments"
rt_begin
rt_fresh_agent_workspace
rt_stage_baselines
mkdir -p outputs/deal_bsd68
cp -al "$REF_OUT/deal_bsd68/sigma_5" outputs/deal_bsd68/sigma_5
rt_agent_eval "$HERE/result"
rt_hidden_test "$HERE/result"
