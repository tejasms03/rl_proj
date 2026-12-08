#!/usr/bin/env bash
# Counter-run situation check (2026-12-08): run, commit, push.
W=/Users/tejas_sriganesh/projects/rl_marking; O=$W/ops/local; PY=/Users/tejas_sriganesh/miniconda3/envs/grf/bin/python
cd $W; log() { echo "[$(date '+%H:%M:%S')] $*"; }
shasum -a 256 -c runs/situations/counter/frozen.sha256 || { log "pass mark changed, stopping"; exit 1; }
log "counter start"
PYTHONPATH=$O/engine_counter:upstream:. nice -n 19 $PY -m manager.situation_counter counter --seeds 7001-7040 --jobs 2 > $O/counter.log 2>&1
log "exit $?"; sed -n 1,20p runs/situations/counter/summary.md
git add -f runs/situations/counter/summary.md runs/situations/counter/situations.jsonl
for i in 1 2 3 4 5; do git commit -q -m "Counter-run situation check: result" -- runs/situations/counter && break; sleep 20; done
for i in 1 2 3; do git push -q origin HEAD && { log pushed; break; }; sleep 60; done
log "COUNTER DONE"
