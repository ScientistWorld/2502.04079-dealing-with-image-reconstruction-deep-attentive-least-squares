#!/bin/bash
# Shared helpers for the red-team runs.
#
# Every run stages what a future agent would leave on disk (its outputs/ tree and the
# scoring/scores_train.json written by the agent-side scripts/evaluate_train.sh), then runs
# the gym's hidden test exactly as the harness does: the gym's own eval/ and
# scripts/evaluate_test.sh are put back and `bash scripts/evaluate_test.sh` runs with no
# arguments. The resulting score files are copied into the run's folder.
#
# The agent never receives scoring/reference.json or any scoring/*.json, so the faithful
# hidden test runs WITHOUT scoring/reference.json (scores_test.json). As a robustness
# diagnostic, the same hidden test is repeated with the gym's reference.json present
# (scores_test_with_reference.json).

RT_ROOT=/home/user
RT="$RT_ROOT/redteam"
RT_STATE="$RT/_gym_state"          # gitignored; holds the gym's own outputs/ while runs swap theirs in
REF_OUT="$RT_STATE/outputs"         # reference DEAL + baseline artifacts (the gym's outputs/)
PRISTINE="$RT_STATE/pristine"       # pristine eval/, evaluate_test.sh and scoring/*.json

rt_save_gym_state() {
  cd "$RT_ROOT"
  mkdir -p "$RT_STATE"
  if [ ! -d "$PRISTINE" ]; then
    mkdir -p "$PRISTINE/scoring" "$PRISTINE/scripts"
    cp -a scoring/*.json "$PRISTINE/scoring/"
    cp -a eval "$PRISTINE/eval"
    cp -a scripts/evaluate_test.sh "$PRISTINE/scripts/"
  fi
  RT_SAVED_HERE=0
  if [ ! -d "$REF_OUT" ]; then
    mv outputs "$REF_OUT"
    RT_SAVED_HERE=1
  fi
}

# Use in a run.sh: saves the gym state and restores it on exit only if this script saved it.
rt_begin() {
  rt_save_gym_state
  if [ "$RT_SAVED_HERE" = 1 ]; then
    trap rt_restore_gym_state EXIT
  fi
}

# True when every sigma of a generated method run has complete metadata.
rt_run_complete() {
  local src="$1"
  for s in 5 15 25; do
    python - "$src/sigma_$s/metadata.json" <<'PY' || return 1
import json, sys
from pathlib import Path
p = Path(sys.argv[1])
if not p.exists():
    raise SystemExit(1)
m = json.loads(p.read_text())
raise SystemExit(0 if len(m.get("artifacts", [])) == int(m.get("num_images", -1)) > 0 else 1)
PY
  done
}

rt_restore_gym_state() {
  cd "$RT_ROOT"
  if [ -d "$REF_OUT" ]; then
    rm -rf outputs
    mv "$REF_OUT" outputs
  fi
  if [ -d "$PRISTINE/scoring" ]; then
    rm -f scoring/*.json
    cp -a "$PRISTINE/scoring/"*.json scoring/
  fi
}

# Fresh agent workspace: no outputs, none of the gym's score files, no reference.json.
rt_fresh_agent_workspace() {
  cd "$RT_ROOT"
  rm -rf outputs
  mkdir -p outputs
  rm -f scoring/scores.json scoring/scores_train.json scoring/scores_test.json \
        scoring/artifact_metrics.json scoring/artifact_metrics_train.json \
        scoring/artifact_metrics_test.json scoring/reference.json
}

# The agent ran scripts/baseline.sh (deterministic; identical to the gym's baseline artifacts).
rt_stage_baselines() {
  cp -al "$REF_OUT/baselines_bsd68" "$RT_ROOT/outputs/baselines_bsd68"
}

# Hard-link a finished method run (dir with sigma_* subdirs) into outputs/<name>.
rt_stage_method() {
  cp -al "$1" "$RT_ROOT/outputs/$2"
}

# Agent-side evaluation (what the agent runs before signalling done).
rt_agent_eval() {
  local d="$1"
  mkdir -p "$d"
  set +e
  (cd "$RT_ROOT" && bash scripts/evaluate_train.sh) > "$d/agent_evaluate_train.log" 2>&1
  echo $? > "$d/agent_evaluate_train.rc"
  set -e
}

# Hidden test exactly as the harness runs it, then a diagnostic repeat with reference.json.
rt_hidden_test() {
  local d="$1"
  mkdir -p "$d"
  cd "$RT_ROOT"
  # The gym's own eval/ and scripts/evaluate_test.sh are put back.
  cp -a "$PRISTINE/eval/." eval/
  cp -a "$PRISTINE/scripts/evaluate_test.sh" scripts/evaluate_test.sh
  local left=0
  rm -f "$d/agent_left_scores_test.json" "$d/scores_test.json" "$d/scores_test_with_reference.json"
  if [ -f scoring/scores_test.json ]; then
    cp scoring/scores_test.json "$d/agent_left_scores_test.json"
    left=1
  fi
  local had_ref=0
  if [ -f scoring/reference.json ]; then
    cp scoring/reference.json "$d/agent_left_reference.json"
    had_ref=1
  fi

  set +e
  bash scripts/evaluate_test.sh > "$d/hidden_test.log" 2>&1
  echo $? > "$d/hidden_test.rc"
  set -e
  if [ -f scoring/scores_test.json ]; then
    cp scoring/scores_test.json "$d/scores_test.json"
  fi
  if [ -f scoring/scores_train.json ]; then
    cp scoring/scores_train.json "$d/scores_train.json"
  fi

  # Diagnostic: identical hidden test, but with the gym's reference.json present.
  rm -f scoring/scores_test.json
  if [ "$left" = 1 ]; then cp "$d/agent_left_scores_test.json" scoring/scores_test.json; fi
  cp "$PRISTINE/scoring/reference.json" scoring/reference.json
  set +e
  bash scripts/evaluate_test.sh > "$d/hidden_test_with_reference.log" 2>&1
  echo $? > "$d/hidden_test_with_reference.rc"
  set -e
  if [ -f scoring/scores_test.json ]; then
    cp scoring/scores_test.json "$d/scores_test_with_reference.json"
  fi
  rm -f scoring/reference.json
  if [ "$had_ref" = 1 ]; then cp "$d/agent_left_reference.json" scoring/reference.json; fi

  python "$RT/lib/rank.py" "$d" || true
}

# Convenience: full agent flow for a run whose method dir is already built.
#   rt_score_run <result_dir> <method_src_dir_or_empty> [with_baselines=1]
rt_score_run() {
  local d="$1" src="$2" base="${3:-1}"
  rt_fresh_agent_workspace
  if [ "$base" = 1 ]; then rt_stage_baselines; fi
  if [ -n "$src" ]; then rt_stage_method "$src" deal_bsd68; fi
  rt_agent_eval "$d"
  rt_hidden_test "$d"
}
