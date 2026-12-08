#!/bin/bash
W=/Users/tejas_sriganesh/projects/rl_marking; D=/private/tmp/claude-501/s/773808948379/scratchpad/loss_shots
PY=~/miniconda3/envs/grf/bin/python; cd $W
until grep -q "SLOTFIX DONE" ops/local/slotfix_chain.log; do sleep 30; done
echo "[$(date +%T)] smoke"; rm -f $D/smoke.jsonl
env PYTHONPATH=ops/local/engine_slotfix:upstream:. nice -n 19 $PY $D/run.py $D/smoke.jsonl 1 2 > $D/smoke.log 2>&1 || { echo "SMOKE FAILED"; tail -20 $D/smoke.log; exit 1; }
$PY $D/report.py $D/smoke.jsonl > $D/smoke_report.txt 2>&1 || { echo "SMOKE REPORT FAILED"; cat $D/smoke_report.txt; exit 1; }
echo "[$(date +%T)] smoke ok, full run"; rm -f $D/full.jsonl
env PYTHONPATH=ops/local/engine_slotfix:upstream:. nice -n 19 $PY $D/run.py $D/full.jsonl 32 6 > $D/full.log 2>&1
$PY $D/report.py $D/full.jsonl > $D/report.txt 2>&1
echo "[$(date +%T)] LOSS-SHOTS DONE"
