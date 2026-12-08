#!/usr/bin/env bash
# Mindset on attackers (2026-12-08): waits for the counter check, runs, commits, pushes.
W=/Users/tejas_sriganesh/projects/rl_marking; O=$W/ops/local; PY=/Users/tejas_sriganesh/miniconda3/envs/grf/bin/python
cd $W; log() { echo "[$(date '+%H:%M:%S')] $*"; }
while pgrep -f "ops/counter.sh" >/dev/null; do sleep 30; done
shasum -a 256 -c runs/situations/mindset_att/frozen.sha256 || { log "pass mark changed, stopping"; exit 1; }
log "mindset_att start"
PYTHONPATH=$O/engine_counter:upstream:. nice -n 19 $PY -m manager.situation_mindset_att mindset_att --seeds 6101-6140 --jobs 2 > $O/mindset_att.log 2>&1
log "exit $?"; sed -n 1,20p runs/situations/mindset_att/summary.md
git add -f runs/situations/mindset_att/summary.md runs/situations/mindset_att/situations.jsonl
for i in 1 2 3 4 5; do git commit -q -m "Mindset on attackers, situation check: result" -- runs/situations/mindset_att && break; sleep 20; done
for i in 1 2 3; do git push -q origin HEAD && { log pushed; break; }; sleep 60; done
log "MINDSET_ATT DONE"
