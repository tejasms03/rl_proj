#!/usr/bin/env bash
# 2026-12-09: build double-team v2 (engine_habit8), inert check, then the v2 prep screen (432 matches).
NAME=v2prep; source ops/guardlib.sh
say "guard start"
if build_engine habit8 && inert_check habit8 habit7 habit6; then
  run_step screen 432 ops/local/engine_habit8 "runs/v2prep_screen/*/*/matches.jsonl" manager.v2prep_screen
else
  say "GATE FAIL: engine_habit8 not usable, screen not run"
fi
git add upstream/third_party/gfootball_engine/src/onthepitch/teamAIcontroller.cpp manager/v2prep_screen.py manager/addon_diagnose.py ops/v2prep_guard.sh ops/pipelines/v2prep.steps
git add -f runs/v2prep_screen/summary.md runs/v2prep_screen/*/*/matches.jsonl ops/local/v2prep_guard.log 2>/dev/null
commit_push "v2 prep screen: crosser vs styles, double-team v2 (cover behind), low block trap press"
guard_end
