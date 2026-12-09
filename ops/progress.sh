#!/usr/bin/env bash
# Night-run progress at a glance (read-only). One look:  bash ops/progress.sh
# Live, refreshing every 30 s (Ctrl-C to stop):         bash ops/progress.sh --live
cd /Users/tejas_sriganesh/projects/rl_marking || exit 1
L=ops/local/night_guard.log
n() { [ -f "$1" ] && wc -l < "$1" | tr -d ' ' || echo 0; }
bar() {  # bar DONE TOTAL
  local d=$1 t=$2 w=30; [ "$t" -le 0 ] && t=1; [ "$d" -gt "$t" ] && d=$t
  local f=$((d * w / t)); printf "[%s%s] %3d%%  %d of %d" "$(printf '%*s' $f '' | tr ' ' '#')" "$(printf '%*s' $((w - f)) '' | tr ' ' '.')" $((d * 100 / t)) $d $t
}
has() { grep -q "$1" $L 2>/dev/null; }
show() {
  clear 2>/dev/null
  echo "NIGHT RUN PROGRESS   $(date '+%H:%M:%S')"
  if pgrep -f night_guard.sh >/dev/null; then echo "status: RUNNING"
  elif has "guard end"; then echo "status: FINISHED  ($(grep 'guard end' $L | tail -1 | cut -c13-))"
  else echo "status: NOT RUNNING and not finished -> see the last log lines below (restart: docs/levers/CONTINGENCY_2026-12-08.md row 3)"; fi
  echo
  S=$(n runs/style_habit_screen/matches.jsonl); H=$(n runs/habit_check/matches.jsonl)
  printf "1. styles vs dribbler + quick counter   "; bar $((S < 144 ? S : 144)) 144; echo
  printf "2. build habit fix (crosser, through)    "
  if has "build: L3"; then echo "FAILED (skipped)"; elif has "inert L1"; then echo "done"; elif pgrep -f "make -j" >/dev/null; then echo "building..."; else echo "waiting"; fi
  printf "3. check the fix changes nothing else    "
  if has "NOT INERT"; then echo "FAILED (habit fix skipped)"; elif grep -q "identical" <(grep "inert" $L 2>/dev/null); then echo "done: identical"; else echo "waiting"; fi
  printf "4. fixed habits show their habit?        "; bar $((H > 264 ? H - 264 : 0)) 48; echo
  has "with a signature" && echo "   -> $(grep 'with a signature' $L | tail -1 | cut -c13-)"
  printf "5. styles vs the fixed habits            "
  if has "style screen 2 not run"; then echo "not needed (no fixed habit passed)"; else bar $((S > 144 ? S - 144 : 0)) 144; echo " (72 per habit that passed)"; fi
  printf "6. save and push results                 "
  if has "pushed"; then echo "done: $(grep pushed $L | tail -1 | cut -c20-)"; elif has "push FAILED"; then echo "FAILED: push by hand"; else echo "waiting"; fi
  echo
  [ -n "$(grep -E 'SKIPPED|STALLED|FAILED' $L 2>/dev/null)" ] && { echo "PROBLEMS (handled automatically unless it says by hand):"; grep -E 'SKIPPED|STALLED|FAILED' $L | tail -5; echo; }
  echo "last log lines:"; tail -4 $L 2>/dev/null
  [ -f runs/style_habit_screen/summary.md ] && { echo; echo "results so far: runs/style_habit_screen/summary.md (written when a step ends)"; }
}
if [ "$1" = "--live" ]; then while true; do show; sleep 30; done; else show; fi
