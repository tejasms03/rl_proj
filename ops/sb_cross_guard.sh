#!/usr/bin/env bash
# Pipeline 2026-12-08 late: (1) second balls on gegenpress, every habit and gap (264 matches, screen);
# (2) crosser v4 (carrier goes wide first): build, inert check, 24-match signature screen.
NAME=sb_cross; source ops/guardlib.sh
say "guard start"
run_step second_ball 264 ops/local/engine_habit5 "runs/second_ball_screen/*/matches.jsonl" manager.second_ball_screen
if build_engine habit7 && inert_check habit7 habit6 habit5; then
  T=$(( $(lines runs/habit_check/matches.jsonl) + 24 - $(grep -c '"arm": "crosser4"' runs/habit_check/matches.jsonl) ))
  run_step crosser4 $T ops/local/engine_habit7 runs/habit_check/matches.jsonl manager.habit_check --arms none crosser4
  PYTHONPATH=upstream:. $PY -m manager.cross_measure > ops/local/cross_measure4.log 2>&1 \
    && say "crosser v4: signature PASS ($(grep crosser4 ops/local/cross_measure4.log | cut -c3-))" \
    || say "GATE FAIL: crosser v4 no signature ($(grep crosser4 ops/local/cross_measure4.log | cut -c3-))"
fi
git add upstream/third_party/gfootball_engine/src/onthepitch/player/controller/elizacontroller.cpp manager/second_ball_screen.py manager/habit_check.py manager/cross_measure.py ops/sb_cross_guard.sh ops/pipelines/sb_cross.steps 2>/dev/null
git add -f runs/second_ball_screen/summary.md runs/second_ball_screen/*/matches.jsonl runs/habit_check/matches.jsonl runs/habit_check/cross_attempts.md ops/local/sb_cross_guard.log 2>/dev/null
commit_push "Second balls across habits and gaps (screen); crosser v4 build, inert check and signature screen"
guard_end
