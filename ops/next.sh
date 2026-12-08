#!/usr/bin/env bash
set -u
S=/Users/tejas_sriganesh/projects/rl_marking/ops/local
W=/Users/tejas_sriganesh/projects/rl_marking
PY=/Users/tejas_sriganesh/miniconda3/envs/grf/bin/python
cd $W
until [ -f $S/runner_style.ready ]; do sleep 20; done   # set once the xG pass mark is frozen
shasum -a 256 -c runs/runner_style/frozen.sha256 || { echo "runner_style pre-registration changed, stopping"; exit 1; }
BREAKER=""; grep -q "PASS" runs/stall_v2/summary.md 2>/dev/null && BREAKER="--stall-breaker"
echo "[$(date '+%H:%M:%S')] runner x style test start ($BREAKER, 6 jobs)"
PYTHONPATH=$S/engine_mind:upstream:. nice -n 19 $PY -m manager.runner_style_test --jobs 6 $BREAKER > $S/runner_style.log 2>&1
echo "[$(date '+%H:%M:%S')] runner x style exit $?"
git add -f runs/runner_style/summary.md runs/runner_style/matches.jsonl
git commit -q -m "Runner x style test: result" && echo committed
git push -q origin HEAD && echo pushed
