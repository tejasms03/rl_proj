#!/bin/bash
S=/private/tmp/claude-501/s/773808948379/scratchpad/overlap_diag; W=/Users/tejas_sriganesh/projects/rl_overlap_diag; PY=~/miniconda3/envs/grf/bin/python
log(){ echo "[$(date +%T)] $*" >> $S/screen_chain.log; }
until grep -q "INERT-FIX-END" $W/ops/local/inert_fix.log 2>/dev/null; do sleep 15; done
grep -q "INERT: identical" $W/ops/local/inert_fix.log || { log "FIX NOT INERT"; exit 1; }
log "fix inert ok; waiting for roles"

mkdir -p $S/screen && cd $S/screen && rm -rf runs
env PYTHONPATH=$W/ops/local/engine_fix:$W/upstream:$W:$S nice -n 19 $PY -m screen overlap_screen --seeds 10516-10516 --jobs 1 > $S/screen_smoke.log 2>&1 || { log "SCREEN SMOKE FAILED"; exit 1; }
rm -rf runs; log "screen smoke ok; full"
env PYTHONPATH=$W/ops/local/engine_fix:$W/upstream:$W:$S nice -n 19 $PY -m screen overlap_screen --seeds 10516-10540 --jobs 2 > $S/screen_full.log 2>&1 && log "SCREEN DONE" || log "SCREEN FAILED"
