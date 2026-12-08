#!/bin/bash
D=/private/tmp/claude-501/s/773808948379/scratchpad/loss_shots
until grep -q -E "LOSS-SHOTS DONE|FAILED" $D/chain.log; do sleep 30; done
grep -q FAILED $D/chain.log && exit 1
~/miniconda3/bin/python $D/render.py $D/full.jsonl /Users/tejas_sriganesh/projects/rl_marking/ops/local/clips 5 > $D/clips.log 2>&1 && echo "[$(date +%T)] CLIPS DONE" >> $D/chain.log || echo "[$(date +%T)] CLIPS FAILED" >> $D/chain.log
