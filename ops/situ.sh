#!/usr/bin/env bash
S=/Users/tejas_sriganesh/projects/rl_marking/ops/local; W=/Users/tejas_sriganesh/projects/rl_marking; cd $W
echo "[$(date '+%H:%M:%S')] situation replay start"
PYTHONPATH=$S/engine_mind:upstream:. nice -n 19 /Users/tejas_sriganesh/miniconda3/envs/grf/bin/python -m manager.situation_replay cb_mindset --seeds 4801-4830 --jobs 2 > $S/situ.log 2>&1
echo "[$(date '+%H:%M:%S')] situation replay exit $?"
git add -f runs/situations/cb_mindset/summary.md runs/situations/cb_mindset/situations.jsonl
git commit -q -m "Situation replay, CB mindset: result" && echo committed
