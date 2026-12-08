#!/usr/bin/env bash
# Press without the chaser slide (2026-12-08): runs, commits, pushes.
W=/Users/tejas_sriganesh/projects/rl_marking; O=$W/ops/local; PY=/Users/tejas_sriganesh/miniconda3/envs/grf/bin/python
cd $W; log() { echo "[$(date '+%H:%M:%S')] $*"; }
shasum -a 256 -c runs/press_noslide/frozen.sha256 || { log "pass mark changed, stopping"; exit 1; }
log "press noslide start"
PYTHONPATH=$O/engine_noslide:upstream:. nice -n 19 $PY -m manager.press_noslide_check --jobs 4 > $O/press_noslide.log 2>&1
log "exit $?"; tail -14 runs/press_noslide/summary.md
git add -f runs/press_noslide/summary.md runs/press_noslide/matches.jsonl
for i in 1 2 3 4 5; do git commit -q -m "Press without the chaser slide: result" -- runs/press_noslide && break; sleep 20; done
for i in 1 2 3; do git push -q origin HEAD && { log pushed; break; }; sleep 60; done
log "PRESS NOSLIDE DONE"
