#!/usr/bin/env bash
# CB duty chain (2026-12-08): inert check of the panic-range build, then the situation replay.
W=/Users/tejas_sriganesh/projects/rl_marking; O=$W/ops/local; PY=/Users/tejas_sriganesh/miniconda3/envs/grf/bin/python
cd $W; log() { echo "[$(date '+%H:%M:%S')] $*"; }
log "inert check"
rm -f $O/inert_duty.npz
PYTHONPATH=$O/engine_duty:upstream:. nice -n 19 $PY -m manager.marking_check --inert-trace $O/inert_duty.npz > $O/inert_duty.log 2>&1
R=$(PYTHONPATH=$O/engine_duty:upstream:. $PY -m manager.marking_check --compare $O/inert_base.npz $O/inert_duty.npz 2>&1 | grep -E "seed|INERT"); echo "$R"
echo "$R" | grep -q "INERT: identical" || { log "NOT INERT, stopping"; exit 1; }
shasum -a 256 -c runs/situations/cb_duty/frozen.sha256 || { log "pass mark changed, stopping"; exit 1; }
log "replay start"
PYTHONPATH=$O/engine_duty:upstream:. nice -n 19 $PY -m manager.situation_cb_duty --seeds 4831-4890 --jobs 2 > $O/duty.log 2>&1
log "replay exit $?"
sed -n 1,12p runs/situations/cb_duty/summary.md
git add -f runs/situations/cb_duty/summary.md runs/situations/cb_duty/situations.jsonl
for i in 1 2 3; do git commit -q -m "CB duty situation check: result" && break; sleep 15; done
for i in 1 2 3; do git push -q origin HEAD && { log pushed; break; }; sleep 60; done
log "DUTY DONE"
