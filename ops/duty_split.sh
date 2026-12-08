#!/usr/bin/env bash
# Duty split (2026-12-08): waits for marking v3, then runs, commits, pushes.
W=/Users/tejas_sriganesh/projects/rl_marking; O=$W/ops/local; PY=/Users/tejas_sriganesh/miniconda3/envs/grf/bin/python
cd $W; log() { echo "[$(date '+%H:%M:%S')] $*"; }
while pgrep -f "ops/marking3.sh" >/dev/null; do sleep 30; done
shasum -a 256 -c runs/duty_split/frozen.sha256 || { log "pass mark changed, stopping"; exit 1; }
log "duty split start"
PYTHONPATH=$O/engine_slide:upstream:. nice -n 19 $PY -m manager.duty_split_check --jobs 4 > $O/duty_split.log 2>&1
log "exit $?"; tail -14 runs/duty_split/summary.md
git add -f runs/duty_split/summary.md runs/duty_split/matches.jsonl
for i in 1 2 3 4 5; do git commit -q -m "Which duty leaks shots: result" && break; sleep 20; done
for i in 1 2 3; do git pull -q --rebase origin attack-run; git push -q origin HEAD && { log pushed; break; }; sleep 60; done
log "DUTY SPLIT DONE"
