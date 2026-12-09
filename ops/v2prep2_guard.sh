#!/usr/bin/env bash
# 2026-12-09: v2 prep screen over all 6 habits x 2 gaps (1584 matches), then confirm 🟢 cells on fresh seeds.
NAME=v2prep2; source ops/guardlib.sh
say "guard start (waits for v2prep)"
while pgrep -f "ops/v2prep_guard.sh" >/dev/null; do sleep 60; done
run_step screen 1584 ops/local/engine_habit8 "runs/v2prep_screen/[ABCD]/*/matches.jsonl" manager.v2prep_screen
PYTHONPATH=ops/local/engine_habit8:upstream:. nice -n 19 $PY -m manager.v2prep_screen --confirm --jobs 6 >> ops/local/v2prep2_confirm.log 2>&1 \
  && say "confirm: done ($(grep -c '| YES |' runs/v2prep_screen/confirm.md) confirmed)" || say "GATE FAIL: confirm step failed (see ops/local/v2prep2_confirm.log)"
git add manager/v2prep_screen.py ops/v2prep2_guard.sh ops/pipelines/v2prep2.steps
git add -f runs/v2prep_screen/summary.md runs/v2prep_screen/confirm.md runs/v2prep_screen/*/*/matches.jsonl ops/local/v2prep2_guard.log 2>/dev/null
commit_push "v2 prep screen: every add-on vs its base style, all 6 habits x equal/weaker, 🟢 cells confirmed on fresh seeds"
guard_end
