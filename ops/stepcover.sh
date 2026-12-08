#!/usr/bin/env bash
# Stepping out suspended during the press (2026-12-08): waits for press_diag, runs, commits, pushes.
W=/Users/tejas_sriganesh/projects/rl_marking; O=$W/ops/local; PY=/Users/tejas_sriganesh/miniconda3/envs/grf/bin/python
cd $W; log() { echo "[$(date '+%H:%M:%S')] $*"; }
while pgrep -f "manager.press_diag" >/dev/null; do sleep 30; done
shasum -a 256 -c runs/stepcover/frozen.sha256 || { log "pass mark changed, stopping"; exit 1; }
log "stepcover start"
PYTHONPATH=$O/engine_stepcover:upstream:. nice -n 19 $PY -m manager.stepcover_check --jobs 4 > $O/stepcover.log 2>&1
log "exit $?"; tail -14 runs/stepcover/summary.md
git add -f runs/stepcover/summary.md runs/stepcover/matches.jsonl
for i in 1 2 3 4 5; do git commit -q -m "Stepping out during the press: result" -- runs/stepcover && break; sleep 20; done
for i in 1 2 3; do git push -q origin HEAD && { log pushed; break; }; sleep 60; done
log "STEPCOVER DONE"
