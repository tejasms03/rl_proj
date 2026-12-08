#!/usr/bin/env bash
# Effect census (2026-12-08): run, commit, push.
W=/Users/tejas_sriganesh/projects/rl_marking; O=$W/ops/local; PY=/Users/tejas_sriganesh/miniconda3/envs/grf/bin/python
cd $W; log() { echo "[$(date '+%H:%M:%S')] $*"; }
shasum -a 256 -c runs/effect_census/frozen.sha256 || { log "pass mark changed, stopping"; exit 1; }
log "census start"
PYTHONPATH=$O/engine_census:upstream:. nice -n 19 $PY -m manager.effect_census --jobs 6 > $O/effect_census.log 2>&1
log "exit $?"; shasum -a 256 -c runs/effect_census/frozen.sha256 | grep -v ': OK'; cat runs/effect_census/summary.md
git add -f runs/effect_census/summary.md runs/effect_census/matches.jsonl
for i in 1 2 3 4 5; do git commit -q -m "Effect census: result" -- runs/effect_census && break; sleep 20; done
for i in 1 2 3; do git push -q origin HEAD && { log pushed; break; }; sleep 60; done
log "CENSUS DONE"
