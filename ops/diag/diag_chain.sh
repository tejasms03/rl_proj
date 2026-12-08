#!/bin/bash
S=/private/tmp/claude-501/s/773808948379/scratchpad; M=/Users/tejas_sriganesh/projects/rl_marking
PY=~/miniconda3/envs/grf/bin/python; L=$S/diag_chain.log
log(){ echo "[$(date +%T)] $*" >> $L; }
true
for n in counter press; do
  D=$S/${n}_diag2; mkdir -p $D/work; cd $D/work; rm -rf runs
  env PYTHONPATH=$M/ops/local/engine_slotfix:$M/upstream:$M:$D nice -n 19 $PY -m diag ${n}_diag --seeds 10600-10600 --jobs 1 > $D/smoke.log 2>&1 || { log "$n SMOKE FAILED"; continue; }
  rm -rf runs; log "$n smoke ok; full"
  [ $n = counter ] && SEEDS=10601-10615 || SEEDS=10701-10715
  env PYTHONPATH=$M/ops/local/engine_slotfix:$M/upstream:$M:$D nice -n 19 $PY -m diag ${n}_diag --seeds $SEEDS --jobs 6 > $D/full.log 2>&1 && log "$n DIAG DONE" || log "$n FULL FAILED"
done
