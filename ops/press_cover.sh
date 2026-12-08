#!/usr/bin/env bash
# Press cover check (2026-12-08): run, commit, push.
W=/Users/tejas_sriganesh/projects/rl_marking; O=$W/ops/local; PY=/Users/tejas_sriganesh/miniconda3/envs/grf/bin/python
cd $W; log() { echo "[$(date '+%H:%M:%S')] $*"; }
shasum -a 256 -c runs/press_cover/frozen.sha256 || { log "pass mark changed, stopping"; exit 1; }
log "press cover start"
PYTHONPATH=$O/engine_cover:upstream:. nice -n 19 $PY -m manager.press_cover_check --jobs 4 > $O/press_cover.log 2>&1
log "exit $?"; tail -14 runs/press_cover/summary.md
git add -f runs/press_cover/summary.md runs/press_cover/matches.jsonl
for i in 1 2 3 4 5; do git commit -q -m "Press cover check: result" -- runs/press_cover && break; sleep 20; done
for i in 1 2 3; do git push -q origin HEAD && { log pushed; break; }; sleep 60; done
log "PRESS COVER DONE"
