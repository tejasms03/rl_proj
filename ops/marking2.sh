#!/usr/bin/env bash
# Tight-marking chain (2026-12-08): wait for build, inert check, situation replay, verdict, commit, push.
W=/Users/tejas_sriganesh/projects/rl_marking; O=$W/ops/local; PY=/Users/tejas_sriganesh/miniconda3/envs/grf/bin/python
cd $W; log() { echo "[$(date '+%H:%M:%S')] $*"; }
log "inert check"
rm -f $O/inert_mark2.npz
PYTHONPATH=$O/engine_mark2:upstream:. nice -n 19 $PY -m manager.marking_check --inert-trace $O/inert_mark2.npz > $O/inert_mark2.log 2>&1
R=$(PYTHONPATH=$O/engine_mark2:upstream:. $PY -m manager.marking_check --compare $O/inert_base.npz $O/inert_mark2.npz 2>&1 | grep -E "seed|INERT"); echo "$R"
echo "$R" | grep -q "INERT: identical" || { log "NOT INERT, stopping"; exit 1; }
shasum -a 256 -c runs/situations/marking_tight_v2/frozen.sha256 || { log "pass mark changed, stopping"; exit 1; }
log "replay start"
PYTHONPATH=$O/engine_mark2:upstream:. nice -n 19 $PY -m manager.situation_marking2 --seeds 5001-5030 --jobs 3 > $O/marking2.log 2>&1
log "replay exit $?"
sed -n 1,12p runs/situations/marking_tight_v2/summary.md; tail -2 runs/situations/marking_tight_v2/summary.md
git add -f runs/situations/marking_tight_v2/summary.md runs/situations/marking_tight_v2/situations.jsonl
for i in 1 2 3; do git commit -q -m "Tight-marking situation check v2: result" && break; sleep 15; done
for i in 1 2 3; do git push -q origin HEAD && { log pushed; break; }; sleep 60; done
log "MARKING2 DONE"
