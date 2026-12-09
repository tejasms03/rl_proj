#!/usr/bin/env bash
# 2026-12-09: style search -- rule_keep and rule_chase vs always_gegen2 (1080 matches).
W=/Users/tejas_sriganesh/projects/rl_mv2; NAME=mv2s; source /Users/tejas_sriganesh/projects/rl_marking/ops/guardlib.sh
E=/Users/tejas_sriganesh/projects/rl_marking/ops/local/engine_habit8
say "guard start"
run_step search 1080 $E runs/manager_v2/style_search/matches.jsonl manager.v2.eval --ckpt none --seeds 15021 15040 --all-combos \
  --out runs/manager_v2/style_search --arms always_gegen2 rule_keep rule_chase
git add -f runs/manager_v2/style_search/summary.md runs/manager_v2/style_search/matches.jsonl ops/mv2s_guard.sh 2>/dev/null
commit_push "Style search: keep-ball when ahead, chase when behind late, vs always gegen2"
guard_end
