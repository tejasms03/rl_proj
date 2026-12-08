#!/bin/bash
S=/private/tmp/claude-501/s/773808948379/scratchpad; M=/Users/tejas_sriganesh/projects/rl_marking; PY=~/miniconda3/envs/grf/bin/python; D=$S/buildup_diag
log(){ echo "[$(date +%T)] $*" >> $D/chain.log; }
until grep -q -E "SCREEN DONE|SCREEN FAILED|SCREEN SMOKE FAILED|NOT INERT" $S/overlap_diag/screen_chain.log 2>/dev/null; do sleep 30; done
until grep -q "ROLES DONE" $M/ops/local/roles_chain.log 2>/dev/null; do sleep 30; done
mkdir -p $D/work && cd $D/work && rm -rf runs
env PYTHONPATH=$M/ops/local/engine_roles:$M/upstream:$M:$D nice -n 19 $PY -m diag buildup_diag --seeds 11000-11000 --jobs 1 > $D/smoke.log 2>&1 || { log "BUILDUP SMOKE FAILED"; exit 1; }
rm -rf runs; log "buildup smoke ok; full"
env PYTHONPATH=$M/ops/local/engine_roles:$M/upstream:$M:$D nice -n 19 $PY -m diag buildup_diag --seeds 11001-11020 --jobs 6 > $D/full.log 2>&1 && log "BUILDUP DONE" || log "BUILDUP FAILED"
