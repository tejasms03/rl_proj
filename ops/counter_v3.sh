#!/usr/bin/env bash
# Counter runs v3 (2026-12-08): run, commit, push.
W=/Users/tejas_sriganesh/projects/rl_marking; O=$W/ops/local; PY=/Users/tejas_sriganesh/miniconda3/envs/grf/bin/python
cd $W; log() { echo "[$(date '+%H:%M:%S')] $*"; }
shasum -a 256 -c runs/situations/counter_v3/frozen.sha256 || { log "pass mark changed, stopping"; exit 1; }
log "counter_v3 start"
PYTHONPATH=$O/engine_counter3:upstream:. nice -n 19 $PY -m manager.situation_counter3 counter_v3 --seeds 7101-7140 --jobs 4 > $O/counter_v3.log 2>&1
log "exit $?"; shasum -a 256 -c runs/situations/counter_v3/frozen.sha256 | grep -v ': OK'; sed -n 1,25p runs/situations/counter_v3/summary.md
git add -f runs/situations/counter_v3/summary.md runs/situations/counter_v3/situations.jsonl
for i in 1 2 3 4 5; do git commit -q -m "Counter runs v3 situation check: result" -- runs/situations/counter_v3 && break; sleep 20; done
for i in 1 2 3; do git push -q origin HEAD && { log pushed; break; }; sleep 60; done
log "COUNTER_V3 DONE"
