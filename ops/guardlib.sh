#!/usr/bin/env bash
# Guard library for unattended pipelines (2026-12-08). Source it from ops/<name>_guard.sh:
#   NAME=<name>; source ops/guardlib.sh
# Every helper logs fixed phrases that ops/watch.sh turns into "CONT <row>.<layer>" lines
# (rows: ops/pipelines/CONTINGENCY.md). Each step must resume from its own matches.jsonl.
W=${W:-/Users/tejas_sriganesh/projects/rl_marking}  # a guard may set W to run in another checkout
PY=${PY:-/Users/tejas_sriganesh/miniconda3/envs/grf/bin/python}
cd $W || exit 1
LOG=ops/local/${NAME}_guard.log
SKIPPED=""
say() { echo "$(date '+%m-%d %H:%M') $*"; }
lines() { cat "$@" 2>/dev/null | wc -l | tr -d ' '; }
busy() { pgrep -f "gfootball|manager\.|mappo\." | wc -l | tr -d ' '; }

# Row 4: other jobs on the cores. L1 wait up to 30 min, L2 go on at nice 19.
wait_cores() {
  local mine=${1:-2}
  [ "$(busy)" -le "$mine" ] && return
  say "waiting: $(busy) other GRF/python jobs running"
  for i in $(seq 1 30); do sleep 60; [ "$(busy)" -le "$mine" ] && return; done
  say "still busy after 30 min; going on anyway"
}

# Row 8: disk. L1 delete smoke folders, L2 delete old screen npz (pass a dir), L3 commit and stop.
disk_check() {
  local old=$1 free
  free=$(df -g . | awk 'NR==2{print $4}')
  [ "$free" -ge 5 ] && return 0
  say "disk low ($free GB) L1: deleting smoke folders"; rm -rf runs/*/smoke
  free=$(df -g . | awk 'NR==2{print $4}'); [ "$free" -ge 5 ] && return 0
  [ -n "$old" ] && { say "disk low ($free GB) L2: deleting $old"; rm -rf "$old"; }
  free=$(df -g . | awk 'NR==2{print $4}'); [ "$free" -ge 2 ] && return 0
  say "disk FULL ($free GB): committing what exists and STOPPING"; commit_push "disk full stop"; exit 1
}

# Rows 1-2: run_step NAME TARGET ENGINE "FILES" MODULE ARGS...
# L1 --jobs 6, L2 --jobs 3, L3 --jobs 1, then SKIPPED. Stall = no new line for 25 min -> kill, retry.
run_step() {
  local name=$1 target=$2 engine=$3 files=$4; shift 4
  for jobs in 6 3 1; do
    [ "$(lines $files)" -ge "$target" ] && { say "$name: complete ($(lines $files)/$target)"; return 0; }
    wait_cores; disk_check
    say "$name: try with --jobs $jobs ($(lines $files)/$target done)"
    PYTHONPATH=$engine:upstream:. nice -n 19 $PY -m "$@" --jobs $jobs >> ops/local/${NAME}_${name}.log 2>&1 &
    local pid=$! last=$(lines $files) quiet=0
    while kill -0 $pid 2>/dev/null; do
      sleep 60; local now=$(lines $files)
      if [ "$now" -gt "$last" ]; then last=$now; quiet=0; else quiet=$((quiet+1)); fi
      if [ $quiet -ge 25 ]; then say "$name: STALLED ($quiet min without a new match) -> kill and retry"
        pkill -P $pid; kill $pid; sleep 5; pkill -9 -P $pid; kill -9 $pid; break; fi
    done
    wait $pid 2>/dev/null; local rc=$?
    [ "$(lines $files)" -ge "$target" ] && { say "$name: complete ($(lines $files)/$target, exit $rc)"; return 0; }
    say "$name: incomplete ($(lines $files)/$target, exit $rc); last error: $(grep -h -E 'Error|Traceback' ops/local/${NAME}_${name}.log | tail -1 | cut -c1-150)"
  done
  say "$name: SKIPPED after 3 tries"; SKIPPED="$SKIPPED $name"; return 1
}

# Row 5: build_engine PIN -> ops/local/lib_PIN + ops/local/engine_PIN. L1 make -j4, L2 make -j1, L3 skip.
build_engine() {
  local pin=$1 E=upstream/third_party/gfootball_engine
  if ! (cd $E && nice -n 19 make -j 4 > $W/ops/local/build_$pin.log 2>&1); then
    say "build: L2 rebuild -j 1"
    (cd $E && nice -n 19 make -j 1 >> $W/ops/local/build_$pin.log 2>&1) && say "build: L2 ok" || { say "build: L3 FAILED"; SKIPPED="$SKIPPED build_$pin"; return 1; }
  fi
  mkdir -p ops/local/lib_$pin ops/local/engine_$pin/gfootball_engine
  cp $E/libgame.dylib ops/local/lib_$pin/
  (cd ops/local/engine_$pin/gfootball_engine && for f in __init__.py data fonts _gameplayfootball.so; do ln -sfn "$(readlink ../../engine_habit5/gfootball_engine/$f)" $f; done && ln -sfn $W/ops/local/lib_$pin/libgame.dylib libgame.dylib)
  say "build: ok, pinned engine_$pin"
}

# Row 6: inert_check PIN REF1 REF2 (reference traces ops/local/inert_<ref>.npz). L1 vs REF1, L2 fresh trace, L3 vs REF2.
inert_check() {
  local pin=$1 r1=$2 r2=$3 R
  cmp() { PYTHONPATH=upstream:. $PY -m manager.marking_check --compare "ops/local/inert_$1.npz" ops/local/inert_$pin.npz 2>&1 | tail -1; }
  trace() { PYTHONPATH=ops/local/engine_$pin:upstream:. nice -n 19 $PY -m manager.marking_check --inert-trace ops/local/inert_$pin.npz >/dev/null 2>&1; }
  trace; R=$(cmp $r1); say "inert L1 vs $r1: $R"
  if [[ "$R" != *identical* ]]; then trace; R=$(cmp $r1); say "inert L2 (fresh trace): $R"; fi
  if [[ "$R" != *identical* ]]; then R=$(cmp $r2); say "inert L3 vs $r2: $R"; fi
  [[ "$R" == *identical* ]] && return 0
  say "NOT INERT: skipping what needs engine_$pin"; SKIPPED="$SKIPPED inert_$pin"; return 1
}

# Rows 9-10: commit_push "message" (files must already be git add'ed). No AI attribution lines.
commit_push() {
  git commit -q -m "$1; skipped:${SKIPPED:- none}" || { [ -f .git/index.lock ] && ! pgrep -x git >/dev/null && rm -f .git/index.lock; git commit -q -m "$1" || say "commit: nothing to commit or failed"; }
  for i in 1 2 3; do
    git push -q origin "$(git branch --show-current)" && { say "pushed $(git log --oneline -1)"; return 0; }
    say "push failed (try $i)"; sleep 60; [ $i -eq 2 ] && git pull -q --rebase origin "$(git branch --show-current)"
  done
  say "push FAILED 3 times: results are committed locally; push by hand"
}

guard_end() { say "guard end; skipped:${SKIPPED:- none}"; }
