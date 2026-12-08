#!/usr/bin/env bash
# Slot-fix re-tests (2026-12-08): marking v4 + counter v4 in parallel, then whole matches. Each commits and pushes.
W=/Users/tejas_sriganesh/projects/rl_marking; O=$W/ops/local; PY=/Users/tejas_sriganesh/miniconda3/envs/grf/bin/python
cd $W; log() { echo "[$(date '+%H:%M:%S')] $*"; }
SH="PYTHONPATH=$O/engine_slotfix:upstream:."
commit() { git add -f "$1/summary.md" "$1/$2"; for i in 1 2 3 4 5; do git commit -q -m "$3" -- "$1" && break; sleep 20; done; for i in 1 2 3; do git push -q origin HEAD && { log "pushed $1"; break; }; sleep 60; done; }
for f in runs/situations/marking_tight_v4 runs/situations/counter_v4 runs/slotfix_matches; do shasum -a 256 -c $f/frozen.sha256 >/dev/null || { log "pass mark changed in $f, stopping"; exit 1; }; done
log "marking v4 + counter v4 start"
( env PYTHONPATH=$O/engine_slotfix:upstream:. nice -n 19 $PY -m manager.situation_marking4 --seeds 10001-10040 --jobs 3 > $O/marking4.log 2>&1; echo "[$(date '+%H:%M:%S')] marking4 exit $?" ) &
( env PYTHONPATH=$O/engine_slotfix:upstream:. nice -n 19 $PY -m manager.situation_counter4 counter_v4 --seeds 10101-10140 --jobs 3 > $O/counter4.log 2>&1; echo "[$(date '+%H:%M:%S')] counter4 exit $?" ) &
wait
shasum -a 256 -c runs/situations/marking_tight_v4/frozen.sha256 runs/situations/counter_v4/frozen.sha256 | grep -v ': OK'
commit runs/situations/marking_tight_v4 situations.jsonl "Marking v4 (right players) situation check: result"
log "MARKING4 DONE"
commit runs/situations/counter_v4 situations.jsonl "Counter runs v4 (right players) situation check: result"
log "COUNTER4 DONE"
log "whole matches start"
env PYTHONPATH=$O/engine_slotfix:upstream:. nice -n 19 $PY -m manager.slotfix_matches --jobs 6 > $O/slotfix_matches.log 2>&1
log "exit $?"; shasum -a 256 -c runs/slotfix_matches/frozen.sha256 | grep -v ': OK'
commit runs/slotfix_matches matches.jsonl "Slot-fix whole matches (press cover, mindset with anchors): result"
log "SLOTFIX DONE"
