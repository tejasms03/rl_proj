#!/usr/bin/env bash
# Unattended chain (2026-12-08). Each step waits for the one before; log: chain.log.
set -u
S=/Users/tejas_sriganesh/projects/rl_marking/ops/local
W=/Users/tejas_sriganesh/projects/rl_marking
PY=/Users/tejas_sriganesh/miniconda3/envs/grf/bin/python
V2OUT=/private/tmp/claude-501/-Users-tejas-sriganesh-projects-rl-ppo/be02457b-bbfb-4628-8db8-595a62b17ebb/tasks/b4mjsw9hi.output
log() { echo "[$(date '+%H:%M:%S')] $*"; }
cd $W

log "1. wait for the mindset engine build"
until grep -q "build exit" $S/build_mind.log 2>/dev/null; do sleep 30; done
grep -q "build exit 0" $S/build_mind.log || { log "BUILD FAILED"; grep -m5 "error:" $S/build_mind.log; exit 1; }
log "build ok"

log "2. mindset inert check (unpatched vs mindset engine, nothing set)"
rm -f $S/inert_mind.npz
PYTHONPATH=$S/engine_mind:upstream:. nice -n 19 $PY -m manager.marking_check --inert-trace $S/inert_mind.npz > $S/inert_mind.log 2>&1
R=$(PYTHONPATH=$S/engine_mind:upstream:. $PY -m manager.marking_check --compare $S/inert_base.npz $S/inert_mind.npz 2>&1 | grep -E "seed|INERT")
echo "$R"
echo "$R" | grep -q "INERT: identical" || { log "MINDSET NOT INERT, stopping"; exit 1; }

log "3. unit tests"
PYTHONPATH=$S/engine_mind:upstream:. nice -n 19 $PY -m pytest -q tests/test_mindset.py tests/test_runner.py tests/test_marking.py > $S/tests_mind.log 2>&1
RC=$?; tail -3 $S/tests_mind.log
[ $RC -eq 0 ] || { log "TESTS FAILED (exit $RC), stopping"; exit 1; }
log "tests ok"
git add manager/ai_env.py upstream/third_party/gfootball_engine/ai.cpp upstream/third_party/gfootball_engine/src upstream/gfootball/env/football_env_core.py upstream/gfootball/env/football_env.py tests/test_mindset.py
git commit -q -m "Engine: per-player mindset (set_mindset), inert when unused" && log "committed engine"

log "4. wait for stall breaker v2 check"
until grep -q "check exit" $V2OUT 2>/dev/null || ! pgrep -f "manager.stall_check_v2" >/dev/null; do sleep 60; done
grep "check exit" $V2OUT
(cd $W && shasum -a 256 -c runs/stall_v2/frozen.sha256) || log "WARNING stall_v2 hash mismatch"
BREAKER=""
if grep -q "PASS" runs/stall_v2/summary.md 2>/dev/null; then BREAKER="--stall-breaker"; fi
log "stall v2: $(grep -m1 -E 'PASS|FAIL' runs/stall_v2/summary.md)"
git add -f runs/stall_v2/summary.md runs/stall_v2/matches.jsonl 2>/dev/null
git commit -q -m "Stall breaker v2 check: result" && log "committed stall v2"

log "5. mindset check ($BREAKER) on 4 jobs"
shasum -a 256 -c runs/mindset/frozen.sha256 || { log "mindset pre-registration changed, stopping"; exit 1; }
PYTHONPATH=$S/engine_mind:upstream:. nice -n 19 $PY -m manager.mindset_check --jobs 4 $BREAKER > $S/mindset.log 2>&1
log "mindset check exit $?"
head -8 runs/mindset/summary.md
git add -f runs/mindset/summary.md runs/mindset/matches.jsonl
git commit -q -m "Mindset check: result" && log "committed mindset"

if [ -x $S/next.sh ]; then log "6. next.sh"; $S/next.sh; log "next.sh exit $?"; fi
git push -q origin HEAD && log pushed
log "CHAIN DONE"
