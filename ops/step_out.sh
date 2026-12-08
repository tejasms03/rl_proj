#!/usr/bin/env bash
# Stepping-out chain (2026-12-08): inert check, situation replay, commit, push.
W=/Users/tejas_sriganesh/projects/rl_marking; O=$W/ops/local; PY=/Users/tejas_sriganesh/miniconda3/envs/grf/bin/python
cd $W; log() { echo "[$(date '+%H:%M:%S')] $*"; }
log "inert check"
rm -f $O/inert_slide.npz
PYTHONPATH=$O/engine_slide:upstream:. nice -n 19 $PY -m manager.marking_check --inert-trace $O/inert_slide.npz > $O/inert_slide.log 2>&1
R=$(PYTHONPATH=$O/engine_slide:upstream:. $PY -m manager.marking_check --compare $O/inert_base.npz $O/inert_slide.npz 2>&1 | grep -E "seed|INERT"); echo "$R"
echo "$R" | grep -q "INERT: identical" || { log "NOT INERT, stopping"; exit 1; }
shasum -a 256 -c runs/situations/step_out/frozen.sha256 || { log "pass mark changed, stopping"; exit 1; }
log "replay start"
PYTHONPATH=$O/engine_slide:upstream:. nice -n 19 $PY -m manager.situation_press step_out --seeds 5091-5150 --jobs 3 > $O/step_out.log 2>&1
log "replay exit $?"
sed -n 1,12p runs/situations/step_out/summary.md; tail -2 runs/situations/step_out/summary.md
git add -f runs/situations/step_out/summary.md runs/situations/step_out/situations.jsonl
for i in 1 2 3; do git commit -q -m "Stepping-out situation check: result" && break; sleep 15; done
for i in 1 2 3; do git push -q origin HEAD && { log pushed; break; }; sleep 60; done
log "STEP OUT DONE"
