#!/usr/bin/env bash
# One-look status of the unattended night run (2026-12-08). Read-only.
cd /Users/tejas_sriganesh/projects/rl_marking; date
echo "== guard"; pgrep -fl "night_guard|style_habit_screen|habit_check|make -j" | cut -c1-110 || echo "nothing running"
echo "== log"; tail -12 ops/local/night_guard.log 2>/dev/null
echo "== style screen: $(wc -l < runs/style_habit_screen/matches.jsonl 2>/dev/null || echo 0) matches"
echo "== habit check: $(wc -l < runs/habit_check/matches.jsonl 2>/dev/null || echo 0) matches"
for f in runs/style_habit_screen/summary.md; do [ -f $f ] && { echo "== $f"; cat $f; }; done
echo "== git"; git log --oneline -3; echo "unpushed: $(git log --oneline origin/attack-run..HEAD | wc -l)"
