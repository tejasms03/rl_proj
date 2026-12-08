#!/usr/bin/env bash
# Tight-marking chain (2026-12-08): wait for build, inert check, situation replay, verdict, commit, push.
W=/Users/tejas_sriganesh/projects/rl_marking; O=$W/ops/local; PY=/Users/tejas_sriganesh/miniconda3/envs/grf/bin/python
cd $W; log() { echo "[$(date '+%H:%M:%S')] $*"; }
until grep -q "build exit" $O/build_mark.log; do sleep 20; done
grep -q "build exit 0" $O/build_mark.log || { log "BUILD FAILED"; grep -m5 "error" $O/build_mark.log; exit 1; }
git add upstream/third_party/gfootball_engine/src
for i in 1 2 3; do git commit -q -m "Engine: ordered man-marker stays 1.5 m goal-side of his man while they have the ball" && break; sleep 15; done
log "inert check"
rm -f $O/inert_mark.npz
PYTHONPATH=$O/engine_mark:upstream:. nice -n 19 $PY -m manager.marking_check --inert-trace $O/inert_mark.npz > $O/inert_mark.log 2>&1
R=$(PYTHONPATH=$O/engine_mark:upstream:. $PY -m manager.marking_check --compare $O/inert_base.npz $O/inert_mark.npz 2>&1 | grep -E "seed|INERT"); echo "$R"
echo "$R" | grep -q "INERT: identical" || { log "NOT INERT, stopping"; exit 1; }
shasum -a 256 -c runs/situations/marking_tight/frozen.sha256 || { log "pass mark changed, stopping"; exit 1; }
log "replay start"
PYTHONPATH=$O/engine_mark:upstream:. nice -n 19 $PY -m manager.situation_marking --seeds 4891-4920 --jobs 2 > $O/marking.log 2>&1
log "replay exit $?"
$PY - >> runs/situations/marking_tight/summary.md <<'PY'
import json, numpy as np
by = {}
for l in open("runs/situations/marking_tight/situations.jsonl"):
    r = json.loads(l); v = r["marking"]["dist_m"]
    if v is not None: by.setdefault(r["seed"], []).append(v)
m = np.array([np.mean(v) for v in by.values()])
ok = m.mean() < 5.0
print(f"\nPass mark (2): mean CB-striker distance with the order {m.mean():.2f} ± {m.std(ddof=1)/np.sqrt(len(m)):.2f} m "
      f"({len(m)} matches) -> {'under 5 m 🟢' if ok else 'not under 5 m 🔴'}. Overall verdict needs (1) and (2).")
PY
sed -n 1,12p runs/situations/marking_tight/summary.md; tail -2 runs/situations/marking_tight/summary.md
git add -f runs/situations/marking_tight/summary.md runs/situations/marking_tight/situations.jsonl
for i in 1 2 3; do git commit -q -m "Tight-marking situation check: result" && break; sleep 15; done
for i in 1 2 3; do git push -q origin HEAD && { log pushed; break; }; sleep 60; done
log "MARKING DONE"
