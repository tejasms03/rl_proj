#!/usr/bin/env bash
# 2026-12-09: manager v2 option C -- data (3 fixed arms), fit reader + table, screen manager C vs always_gegen2.
W=/Users/tejas_sriganesh/projects/rl_mv2; NAME=mv2c; source /Users/tejas_sriganesh/projects/rl_marking/ops/guardlib.sh
E=/Users/tejas_sriganesh/projects/rl_marking/ops/local/engine_habit8
say "guard start"
run_step data 1080 $E runs/manager_v2/habit_data/matches.jsonl manager.v2.eval --ckpt none --seeds 15001 15020 --all-combos \
  --out runs/manager_v2/habit_data --arms always_gegen2 always_lowblock_cp always_default
until [ -f manager/v2/reader.py ]; do sleep 60; done
PYTHONPATH=$E:upstream:. nice -n 19 $PY -m manager.v2.reader fit > ops/local/mv2c_fit.log 2>&1 && say "fit: done" || say "GATE FAIL: reader fit failed (ops/local/mv2c_fit.log)"
[ -f runs/manager_v2/reader/model.json ] && run_step screenC 1440 $E runs/manager_v2/screen_C/matches.jsonl manager.v2.eval --ckpt none \
  --seeds 15800 15839 --all-combos --out runs/manager_v2/screen_C --arms always_gegen2 reader
git add manager/v2 ops/mv2c_guard.sh; git add -f runs/manager_v2/habit_data/summary.md runs/manager_v2/reader runs/manager_v2/screen_C/summary.md runs/manager_v2/screen_C/matches.jsonl runs/manager_v2/v2a/log.jsonl 2>/dev/null
commit_push "Manager v2 C: habit data, reader + style table, screen vs always_gegen2"
guard_end
