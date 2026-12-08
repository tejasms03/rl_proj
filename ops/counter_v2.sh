#!/usr/bin/env bash
# Counter runs v2 (2026-12-08): run, commit, push.
W=/Users/tejas_sriganesh/projects/rl_marking; O=$W/ops/local; PY=/Users/tejas_sriganesh/miniconda3/envs/grf/bin/python
cd $W; log() { echo "[$(date '+%H:%M:%S')] $*"; }
shasum -a 256 -c runs/situations/counter_v2/frozen.sha256 || { log "pass mark changed, stopping"; exit 1; }
log "counter_v2 start"
PYTHONPATH=$O/engine_counter2:upstream:. nice -n 19 $PY -m manager.situation_counter2 counter_v2 --seeds 7041-7080 --jobs 2 > $O/counter_v2.log 2>&1
log "exit $?"; sed -n 1,20p runs/situations/counter_v2/summary.md
git add -f runs/situations/counter_v2/summary.md runs/situations/counter_v2/situations.jsonl
for i in 1 2 3 4 5; do git commit -q -m "Counter runs v2 situation check: result" -- runs/situations/counter_v2 && break; sleep 20; done
for i in 1 2 3; do git push -q origin HEAD && { log pushed; break; }; sleep 60; done
log "COUNTER_V2 DONE"
