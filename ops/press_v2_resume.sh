#!/usr/bin/env bash
# Resume the pressing v2 replay (paused 03:10 to give the freeze re-check the cores) once
# ops/queue_duties.sh has ended; the tool resumes from its situations.jsonl.
W=/Users/tejas_sriganesh/projects/rl_marking; O=$W/ops/local; PY=/Users/tejas_sriganesh/miniconda3/envs/grf/bin/python
cd $W; log() { echo "[$(date '+%H:%M:%S')] $*"; }
while kill -0 89550 2>/dev/null; do sleep 30; done
log "freeze chain ended; press_v2 resume"
shasum -a 256 -c runs/situations/press_v2/frozen.sha256 || { log "pass mark changed, stopping"; exit 1; }
PYTHONPATH=$O/engine_slide:upstream:. nice -n 19 $PY -m manager.situation_press2 press_v2 --seeds 5161-5200 --jobs 4 > $O/press_v2.log 2>&1
log "press_v2 exit $?"; sed -n 5,9p runs/situations/press_v2/summary.md
git add -f runs/situations/press_v2/summary.md runs/situations/press_v2/situations.jsonl
for i in 1 2 3 4 5; do git commit -q -m "Pressing situation check v2: result" && break; sleep 20; done
for i in 1 2 3; do git pull -q --rebase origin attack-run; git push -q origin HEAD && { log pushed; break; }; sleep 60; done
log "PRESS_V2 DONE"
