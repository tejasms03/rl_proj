#!/usr/bin/env bash
# CB on-ball roles chain (2026-12-08): inert check, situation replay, commit, push.
W=/Users/tejas_sriganesh/projects/rl_marking; O=$W/ops/local; PY=/Users/tejas_sriganesh/miniconda3/envs/grf/bin/python
cd $W; log() { echo "[$(date '+%H:%M:%S')] $*"; }
log "inert check"
rm -f $O/inert_style.npz
PYTHONPATH=$O/engine_style:upstream:. nice -n 19 $PY -m manager.marking_check --inert-trace $O/inert_style.npz > $O/inert_style.log 2>&1
R=$(PYTHONPATH=$O/engine_style:upstream:. $PY -m manager.marking_check --compare $O/inert_base.npz $O/inert_style.npz 2>&1 | grep -E "seed|INERT"); echo "$R"
echo "$R" | grep -q "INERT: identical" || { log "NOT INERT, stopping"; exit 1; }
shasum -a 256 -c runs/situations/cb_roles/frozen.sha256 || { log "pass mark changed, stopping"; exit 1; }
log "replay start"
PYTHONPATH=$O/engine_style:upstream:. nice -n 19 $PY -m manager.situation_onball --seeds 5031-5090 --jobs 3 > $O/cb_roles.log 2>&1
log "replay exit $?"
sed -n 1,12p runs/situations/cb_roles/summary.md; tail -2 runs/situations/cb_roles/summary.md
git add -f runs/situations/cb_roles/summary.md runs/situations/cb_roles/situations.jsonl
for i in 1 2 3; do git commit -q -m "CB on-ball roles situation check: result" && break; sleep 15; done
for i in 1 2 3; do git push -q origin HEAD && { log pushed; break; }; sleep 60; done
log "CB ROLES DONE"
