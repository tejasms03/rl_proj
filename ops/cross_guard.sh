#!/usr/bin/env bash
# Crosser v3 chain (2026-12-08), after the strength-gap screen. Fallback layers as
# docs/levers/CONTINGENCY_2026-12-08.md (rows 1-12). Log: ops/local/cross_guard.log
W=/Users/tejas_sriganesh/projects/rl_marking; PY=/Users/tejas_sriganesh/miniconda3/envs/grf/bin/python
cd $W || exit 1
say() { echo "$(date '+%m-%d %H:%M') $*"; }
lines() { cat "$@" 2>/dev/null | wc -l | tr -d ' '; }
SKIPPED=""
# run_step NAME TARGET ENGINE "FILES" MODULE ARGS... ; L1 jobs 6, L2 jobs 3, L3 jobs 1 then skip
run_step() {
  local name=$1 target=$2 engine=$3 files=$4; shift 4
  for jobs in 6 3 1; do
    [ "$(lines $files)" -ge "$target" ] && { say "$name: complete ($(lines $files)/$target)"; return 0; }
    n=$(pgrep -f "gfootball|manager\.|mappo\." | wc -l | tr -d ' ')
    if [ "$n" -gt 2 ]; then say "waiting: $n other GRF/python jobs running"; for i in $(seq 1 30); do sleep 60; [ "$(pgrep -f "gfootball|manager\.|mappo\." | wc -l | tr -d ' ')" -le 2 ] && break; [ $i -eq 30 ] && say "still busy after 30 min; going on anyway"; done; fi
    say "$name: try with --jobs $jobs ($(lines $files)/$target done)"
    PYTHONPATH=$engine:upstream:. nice -n 19 $PY -m "$@" --jobs $jobs >> ops/local/night_${name}.log 2>&1 &
    local pid=$! last=$(lines $files) quiet=0
    while kill -0 $pid 2>/dev/null; do
      sleep 60; local now=$(lines $files)
      if [ "$now" -gt "$last" ]; then last=$now; quiet=0; else quiet=$((quiet+1)); fi
      if [ $quiet -ge 25 ]; then say "$name: STALLED ($quiet min without a new match) -> kill and retry"; pkill -P $pid; kill $pid; sleep 5; pkill -9 -P $pid; kill -9 $pid; break; fi
    done
    wait $pid 2>/dev/null; local rc=$?
    [ "$(lines $files)" -ge "$target" ] && { say "$name: complete ($(lines $files)/$target, exit $rc)"; return 0; }
    say "$name: incomplete ($(lines $files)/$target, exit $rc); last error: $(grep -h -E 'Error|Traceback' ops/local/night_${name}.log | tail -1 | cut -c1-150)"
  done
  say "$name: SKIPPED after 3 tries"; SKIPPED="$SKIPPED $name"; return 1
}
say "guard start (waits for the strength-gap screen)"
while pgrep -f "gap_guard.sh" >/dev/null; do sleep 60; done
say "gap screen finished; building crosser v3"
V3=1
(cd upstream/third_party/gfootball_engine && nice -n 19 make -j 4 > ../../../ops/local/build_habit6.log 2>&1) || {
  say "build: L2 rebuild -j 1"
  (cd upstream/third_party/gfootball_engine && nice -n 19 make -j 1 >> ../../../ops/local/build_habit6.log 2>&1) && say "build: L2 ok" || { say "build: L3 FAILED, skip crosser v3"; V3=0; SKIPPED="$SKIPPED build"; }
}
if [ $V3 -eq 1 ]; then
  mkdir -p ops/local/lib_habit6 ops/local/engine_habit6/gfootball_engine
  cp upstream/third_party/gfootball_engine/libgame.dylib ops/local/lib_habit6/
  (cd ops/local/engine_habit6/gfootball_engine && for f in __init__.py data fonts _gameplayfootball.so; do ln -sfn "$(readlink ../../engine_habit4/gfootball_engine/$f)" $f; done && ln -sfn $W/ops/local/lib_habit6/libgame.dylib libgame.dylib)
  inert() { PYTHONPATH=upstream:. $PY -m manager.marking_check --compare "$1" ops/local/inert_habit6.npz 2>&1 | tail -1; }
  PYTHONPATH=ops/local/engine_habit6:upstream:. nice -n 19 $PY -m manager.marking_check --inert-trace ops/local/inert_habit6.npz >/dev/null 2>&1
  R=$(inert ops/local/inert_habit5.npz); say "inert L1 vs habit5: $R"
  if [[ "$R" != *identical* ]]; then PYTHONPATH=ops/local/engine_habit6:upstream:. nice -n 19 $PY -m manager.marking_check --inert-trace ops/local/inert_habit6.npz >/dev/null 2>&1; R=$(inert ops/local/inert_habit5.npz); say "inert L2 (fresh trace): $R"; fi
  if [[ "$R" != *identical* ]]; then R=$(inert ops/local/inert_habit4.npz); say "inert L3 vs habit4: $R"; fi
  [[ "$R" == *identical* ]] || { say "NOT INERT: skip crosser v3"; V3=0; SKIPPED="$SKIPPED inert"; }
fi
if [ $V3 -eq 1 ]; then
  T=$(( $(lines runs/habit_check/matches.jsonl) + 24 - $(grep -c '"arm": "crosser3"' runs/habit_check/matches.jsonl) ))
  run_step habit6 $T ops/local/engine_habit6 runs/habit_check/matches.jsonl manager.habit_check --arms none crosser3
  PYTHONPATH=upstream:. $PY -m manager.cross_measure > ops/local/cross_measure.log 2>&1; RC=$?
  say "crosser v3 signature (crosses attempted): $(grep crosser3 ops/local/cross_measure.log | cut -c3-)"
  if [ $RC -eq 0 ]; then
    say "habits v3 with a signature (> 2 SE): crosser"
    run_step crossstyle 288 ops/local/engine_habit6 runs/style_habit_screen/matches.jsonl manager.style_habit_screen --habits crosser
    run_step crossgap 576 ops/local/engine_habit6 "runs/style_gap_screen/weaker/matches.jsonl runs/style_gap_screen/stronger/matches.jsonl" manager.style_gap_screen --habits crosser
    $PY -c "import manager.style_gap_screen as g; open('runs/style_gap_screen/summary.md','w').write(g.summarise()+'\n')" 2>> ops/local/night_crossgap.log
  else
    say "no v2 habit shows its signature: style screen 2 not run (crosser v3 still no signature; next: make the carrier go wide, by hand)"
  fi
fi
say "finish: commit and push"
git add upstream/third_party/gfootball_engine/src/onthepitch/player/controller/elizacontroller.cpp manager/habit_check.py manager/cross_measure.py manager/style_gap_screen.py ops/cross_guard.sh 2>/dev/null
git add -f runs/habit_check/summary.md runs/habit_check/matches.jsonl runs/habit_check/cross_attempts.md runs/style_habit_screen/summary.md runs/style_habit_screen/matches.jsonl runs/style_gap_screen/summary.md runs/style_gap_screen/weaker/matches.jsonl runs/style_gap_screen/stronger/matches.jsonl ops/local/cross_guard.log 2>/dev/null
git commit -q -m "Crosser v3 (hard rule) chain: build, inert, signature, style + gap screens; skipped:${SKIPPED:- none}" || { [ -f .git/index.lock ] && ! pgrep -x git >/dev/null && rm -f .git/index.lock; git commit -q -m "Crosser v3 chain" || say "commit: nothing to commit or failed"; }
for i in 1 2 3; do
  git push -q origin attack-run && { say "pushed $(git log --oneline -1)"; break; }
  say "push failed (try $i)"; sleep 60; [ $i -eq 2 ] && git pull -q --rebase origin attack-run
  [ $i -eq 3 ] && say "push FAILED 3 times: results are committed locally; push by hand"
done
say "guard end; skipped:${SKIPPED:- none}"
