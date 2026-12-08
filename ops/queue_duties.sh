#!/usr/bin/env bash
# Pressing v2 + duty freeze re-check (2026-12-08), in parallel; each commits and pushes its result.
W=/Users/tejas_sriganesh/projects/rl_marking; O=$W/ops/local; PY=/Users/tejas_sriganesh/miniconda3/envs/grf/bin/python
cd $W; log() { echo "[$(date '+%H:%M:%S')] $*"; }
E=$O/engine_slide   # inert check for this build passed in ops/step_out.sh
fin() { # $1 = files, $2 = message
  git add -f $1
  for i in 1 2 3 4 5; do git commit -q -m "$2" && break; sleep 20; done
  for i in 1 2 3; do git pull -q --rebase origin attack-run 2>/dev/null; git push -q origin HEAD && { log "pushed: $2"; break; }; sleep 60; done
}
(
  shasum -a 256 -c runs/situations/press_v2/frozen.sha256 || { log "press_v2 pass mark changed, stopping"; exit 1; }
  log "press_v2 start"
  PYTHONPATH=$E:upstream:. nice -n 19 $PY -m manager.situation_press2 press_v2 --seeds 5161-5200 --jobs 2 > $O/press_v2.log 2>&1
  log "press_v2 exit $?"; sed -n 5,9p runs/situations/press_v2/summary.md
  fin "runs/situations/press_v2/summary.md runs/situations/press_v2/situations.jsonl" "Pressing situation check v2: result"
  log "PRESS_V2 DONE"
) &
(
  shasum -a 256 -c runs/duty_freeze/frozen.sha256 || { log "duty_freeze pass mark changed, stopping"; exit 1; }
  log "duty_freeze start"
  PYTHONPATH=$E:upstream:. nice -n 19 $PY -m manager.duty_freeze_check --jobs 4 > $O/duty_freeze.log 2>&1
  log "duty_freeze exit $?"; sed -n 5,9p runs/duty_freeze/summary.md
  fin "runs/duty_freeze/summary.md runs/duty_freeze/matches.jsonl" "Duty freeze re-check: result"
  log "DUTY_FREEZE DONE"
) &
wait
log "QUEUE DONE"
