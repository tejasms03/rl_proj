#!/usr/bin/env bash
# Marking v3 (2026-12-08): waits for the press_v2 resume chain, then replays, commits, pushes.
W=/Users/tejas_sriganesh/projects/rl_marking; O=$W/ops/local; PY=/Users/tejas_sriganesh/miniconda3/envs/grf/bin/python
cd $W; log() { echo "[$(date '+%H:%M:%S')] $*"; }
while pgrep -f "press_v2_resume.sh|queue_duties.sh" >/dev/null; do sleep 30; done
shasum -a 256 -c runs/situations/marking_tight_v3/frozen.sha256 || { log "pass mark changed, stopping"; exit 1; }
log "marking v3 start"
PYTHONPATH=$O/engine_slide:upstream:. nice -n 19 $PY -m manager.situation_marking3 --seeds 5301-5340 --jobs 4 > $O/marking3.log 2>&1
log "exit $?"; sed -n 5,9p runs/situations/marking_tight_v3/summary.md; tail -2 runs/situations/marking_tight_v3/summary.md
git add -f runs/situations/marking_tight_v3/summary.md runs/situations/marking_tight_v3/situations.jsonl
for i in 1 2 3 4 5; do git commit -q -m "Tight-marking situation check v3: result" && break; sleep 20; done
for i in 1 2 3; do git pull -q --rebase origin attack-run; git push -q origin HEAD && { log pushed; break; }; sleep 60; done
log "MARKING3 DONE"
