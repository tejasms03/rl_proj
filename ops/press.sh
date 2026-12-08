#!/usr/bin/env bash
# Pressing chain (2026-12-08): inert check of the press build, situation replay, commit, push.
W=/Users/tejas_sriganesh/projects/rl_marking; O=$W/ops/local; PY=/Users/tejas_sriganesh/miniconda3/envs/grf/bin/python
cd $W; log() { echo "[$(date '+%H:%M:%S')] $*"; }
log "inert check"
rm -f $O/inert_press.npz
PYTHONPATH=$O/engine_press:upstream:. nice -n 19 $PY -m manager.marking_check --inert-trace $O/inert_press.npz > $O/inert_press.log 2>&1
R=$(PYTHONPATH=$O/engine_press:upstream:. $PY -m manager.marking_check --compare $O/inert_base.npz $O/inert_press.npz 2>&1 | grep -E "seed|INERT"); echo "$R"
echo "$R" | grep -q "INERT: identical" || { log "NOT INERT, stopping"; exit 1; }
shasum -a 256 -c runs/situations/press/frozen.sha256 || { log "pass mark changed, stopping"; exit 1; }
log "replay start"
PYTHONPATH=$O/engine_press:upstream:. nice -n 19 $PY -m manager.situation_press press --seeds 4921-4950 --jobs 3 > $O/press.log 2>&1
log "replay exit $?"
sed -n 1,10p runs/situations/press/summary.md
git add -f runs/situations/press/summary.md runs/situations/press/situations.jsonl
for i in 1 2 3; do git commit -q -m "Pressing situation check: result" && break; sleep 15; done
for i in 1 2 3; do git push -q origin HEAD && { log pushed; break; }; sleep 60; done
log "PRESS DONE"
