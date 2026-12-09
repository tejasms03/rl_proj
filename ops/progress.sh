#!/usr/bin/env bash
# Night-run progress at a glance (read-only). One look:  bash ops/progress.sh
# Live, refreshing every 30 s (Ctrl-C to stop):         bash ops/progress.sh --live
# Strength-gap screen instead of the night run:          bash ops/progress.sh gap --live
# Crosser v3 chain (runs after the gap screen):          bash ops/progress.sh cross --live
cd /Users/tejas_sriganesh/projects/rl_marking || exit 1
MODE=night; [ "$1" = "gap" ] && { MODE=gap; shift; }; [ "$1" = "cross" ] && { MODE=cross; shift; }
L=ops/local/night_guard.log; [ $MODE = gap ] && L=ops/local/gap_guard.log; [ $MODE = cross ] && L=ops/local/cross_guard.log
n() { [ -f "$1" ] && wc -l < "$1" | tr -d ' ' || echo 0; }
bar() {  # bar DONE TOTAL
  local d=$1 t=$2 w=30; [ "$t" -le 0 ] && t=1; [ "$d" -gt "$t" ] && d=$t
  local f=$((d * w / t)); printf "[%s%s] %3d%%  %d of %d" "$(printf '%*s' $f '' | tr ' ' '#')" "$(printf '%*s' $((w - f)) '' | tr ' ' '.')" $((d * 100 / t)) $d $t
}
has() { grep -q "$1" $L 2>/dev/null; }
# Contingency layers used, as "CONT <row>.<layer>" (rows = docs/levers/CONTINGENCY_2026-12-08.md).
cont() {
  local out
  out=$(awk '
    /incomplete \(/        { split($0,a," incomplete"); last=$0; sub(/.*last error: /,"",last);
                              print "CONT 1.x  " $3 " crashed or stopped early (" (last==""?"no error text":last) ")"; next }
    /STALLED/               { print "CONT 2.x  " $3 " no new match for 25 min -> killed, retrying"; next }
    /try with --jobs 3/     { print "CONT 1-2.2  " $3 " retry with 3 jobs"; next }
    /try with --jobs 1/     { print "CONT 1-2.3  " $3 " retry with 1 job"; next }
    /SKIPPED after 3 tries/ { print "CONT 1-2.3  " $3 " SKIPPED after 3 tries (other steps go on)"; next }
    /waiting: .* other/     { print "CONT 4.1  other jobs using the cores -> waiting up to 30 min"; next }
    /still busy/            { print "CONT 4.2  cores still busy -> going on at low priority"; next }
    /build: L2 rebuild/     { print "CONT 5.2  engine build failed -> rebuilding on 1 core"; next }
    /build: L2 ok/          { print "CONT 5.2  rebuild worked"; next }
    /build: L3/             { print "CONT 5.3  rebuild failed -> habit fix SKIPPED"; next }
    /inert L1 vs habit4/ && !/identical/ { print "CONT 6.1  fix changed ordinary matches vs habit4 build"; next }
    /inert L2/              { print "CONT 6.2  regenerated the reference: " ($0 ~ /identical/ ? "now identical, OK" : "still different"); next }
    /inert L3/              { print "CONT 6.3  compared with style1 build: " ($0 ~ /identical/ ? "identical, OK" : "still different"); next }
    /NOT INERT/             { print "CONT 6.3  NOT INERT -> habit fix SKIPPED"; next }
    /style screen 2 not run/{ print "CONT 7.2  no fixed habit shows its habit -> step 5 not run"; next }
    /disk low.*L1/          { print "CONT 8.1  disk low -> deleted smoke folders"; next }
    /disk low.*L2/          { print "CONT 8.2  disk low -> deleted old screen match files"; next }
    /disk FULL/             { print "CONT 8.3  disk full -> committed what exists and STOPPED"; next }
    /commit: nothing/       { print "CONT 9.2  commit: nothing to commit or failed"; next }
    /push failed \(try 1\)/ { print "CONT 10.1  push failed -> retry in 60 s"; next }
    /push failed \(try 2\)/ { print "CONT 10.2  push failed again -> pull --rebase, then push"; next }
    /push failed \(try 3\)/ { print "CONT 10.3  push failed 3 times"; next }
    /push FAILED/           { print "CONT 10.3  results committed locally -> PUSH BY HAND"; next }
  ' $L 2>/dev/null)
  if ! pgrep -f ${MODE}_guard.sh >/dev/null && ! has "guard end"; then
    out="$out
CONT 11.1  guard stopped before the end -> finished matches are kept; restart BY HAND (contingency doc row 3)"
  fi
  if [ -n "$out" ]; then
    echo "CONTINGENCY LAYERS USED (row.layer, see docs/levers/CONTINGENCY_2026-12-08.md):"
    echo "$out" | sed '/^$/d' | tail -12; echo
  else
    echo "contingency layers used: none (everything on plan)"; echo
  fi
}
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
  cont
  echo "last log lines:"; tail -4 $L 2>/dev/null
  [ -f runs/style_habit_screen/summary.md ] && { echo; echo "results so far: runs/style_habit_screen/summary.md (written when a step ends)"; }
}
show_gap() {
  clear 2>/dev/null
  echo "STRENGTH-GAP SCREEN PROGRESS   $(date '+%H:%M:%S')"
  if pgrep -f gap_guard.sh >/dev/null; then echo "status: RUNNING"
  elif has "guard end"; then echo "status: FINISHED  ($(grep 'guard end' $L | tail -1 | cut -c13-))"
  else echo "status: NOT RUNNING and not finished -> see the last log lines below (restart: nohup caffeinate -i -s bash ops/gap_guard.sh >> ops/local/gap_guard.log 2>&1 &)"; fi
  echo
  local w=$(n runs/style_gap_screen/weaker/matches.jsonl) s=$(n runs/style_gap_screen/stronger/matches.jsonl)
  printf "1. we are weaker   (0.5 v 0.95)   "; bar $w 216; echo
  printf "2. we are stronger (0.95 v 0.5)   "; bar $s 216; echo
  printf "   all                            "; bar $((w + s)) 432; echo
  printf "3. save and push results          "
  if has "pushed"; then echo "done: $(grep pushed $L | tail -1 | cut -c20-)"; elif has "push FAILED"; then echo "FAILED: push by hand"; else echo "waiting"; fi
  echo
  cont
  echo "last log lines:"; tail -4 $L 2>/dev/null
  [ -f runs/style_gap_screen/summary.md ] && { echo; echo "results: runs/style_gap_screen/summary.md"; }
}
show_cross() {
  clear 2>/dev/null
  echo "CROSSER V3 CHAIN PROGRESS   $(date '+%H:%M:%S')"
  if pgrep -f cross_guard.sh >/dev/null; then
    if has "gap screen finished"; then echo "status: RUNNING"; else echo "status: WAITING for the strength-gap screen to finish"; fi
  elif has "guard end"; then echo "status: FINISHED  ($(grep 'guard end' $L | tail -1 | cut -c13-))"
  else echo "status: NOT RUNNING and not finished -> restart: nohup caffeinate -i -s bash ops/cross_guard.sh >> ops/local/cross_guard.log 2>&1 &"; fi
  echo
  local c3=$(grep -c '"arm": "crosser3"' runs/habit_check/matches.jsonl 2>/dev/null) S=$(n runs/style_habit_screen/matches.jsonl)
  local G=$(( $(n runs/style_gap_screen/weaker/matches.jsonl) + $(n runs/style_gap_screen/stronger/matches.jsonl) ))
  printf "1. build crosser v3                  "; if has "build: L3"; then echo "FAILED (skipped)"; elif has "inert L1"; then echo "done"; elif pgrep -f "make -j" >/dev/null; then echo "building..."; else echo "waiting"; fi
  printf "2. check it changes nothing else     "; if has "NOT INERT"; then echo "FAILED (skipped)"; elif grep -q identical <(grep inert $L 2>/dev/null); then echo "done: identical"; else echo "waiting"; fi
  printf "3. does the crosser cross now?       "; bar ${c3:-0} 24; echo
  has "crosser v3 signature" && echo "   -> $(grep 'crosser v3 signature' $L | tail -1 | cut -c13-)"
  printf "4. styles vs crosser, equal strength "; if has "still no signature"; then echo "not needed (no signature)"; else bar $((S > 216 ? S - 216 : 0)) 72; echo; fi
  printf "5. styles vs crosser, strength gaps  "; if has "still no signature"; then echo "not needed (no signature)"; else bar $((G > 432 ? G - 432 : 0)) 144; echo; fi
  printf "6. save and push results            "; if has "pushed"; then echo "done: $(grep pushed $L | tail -1 | cut -c20-)"; elif has "push FAILED"; then echo "FAILED: push by hand"; else echo "waiting"; fi
  echo
  cont
  echo "last log lines:"; tail -4 $L 2>/dev/null
}
[ $MODE = gap ] && show() { show_gap; }
[ $MODE = cross ] && show() { show_cross; }
if [ "$1" = "--live" ]; then while true; do show; sleep 30; done; else show; fi
