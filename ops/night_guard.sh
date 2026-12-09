#!/usr/bin/env bash
# Night guard (2026-12-08): the same steps as ops/local/queue_night.sh, with three fallback layers per
# failure (docs/levers/CONTINGENCY_2026-12-08.md). Every step resumes from its matches.jsonl, so a
# retry never repeats a finished match. Log: ops/local/night_guard.log. Run detached:
#   nohup caffeinate -i -s bash ops/night_guard.sh > ops/local/night_guard.log 2>&1 &
W=/Users/tejas_sriganesh/projects/rl_marking
PY=/Users/tejas_sriganesh/miniconda3/envs/grf/bin/python
cd $W || exit 1
say() { echo "$(date '+%m-%d %H:%M') $*"; }
lines() { [ -f "$1" ] && wc -l < "$1" | tr -d ' ' || echo 0; }
STALL_MIN=25          # no new match in this many minutes = stalled
SKIPPED=""

# run_step NAME JSONL TARGET_LINES ENGINE CMD... : runs CMD (a python -m module with --jobs N last)
# L1 jobs 6 -> L2 jobs 3 (after a crash or stall) -> L3 jobs 1, then skip and log.
run_step() {
  local name=$1 jsonl=$2 target=$3 engine=$4; shift 4
  for jobs in 6 3 1; do
    [ "$(lines $jsonl)" -ge "$target" ] && { say "$name: complete ($(lines $jsonl)/$target)"; return 0; }
    wait_cores
    say "$name: try with --jobs $jobs ($(lines $jsonl)/$target done)"
    PYTHONPATH=$engine:upstream:. nice -n 19 $PY -m "$@" --jobs $jobs >> ops/local/night_${name}.log 2>&1 &
    local pid=$! last=$(lines $jsonl) quiet=0
    while kill -0 $pid 2>/dev/null; do
      sleep 60
      local now=$(lines $jsonl)
      if [ "$now" -gt "$last" ]; then last=$now; quiet=0; else quiet=$((quiet+1)); fi
      if [ $quiet -ge $STALL_MIN ]; then
        say "$name: STALLED ($quiet min without a new match) -> kill and retry"
        pkill -P $pid 2>/dev/null; kill $pid 2>/dev/null; sleep 5; pkill -9 -P $pid 2>/dev/null; kill -9 $pid 2>/dev/null
        break
      fi
    done
    wait $pid 2>/dev/null; local rc=$?
    [ "$(lines $jsonl)" -ge "$target" ] && { say "$name: complete ($(lines $jsonl)/$target, exit $rc)"; return 0; }
    say "$name: incomplete ($(lines $jsonl)/$target, exit $rc); last error: $(grep -h -E 'Error|Traceback' ops/local/night_${name}.log | tail -1 | cut -c1-150)"
    clean_disk
  done
  say "$name: SKIPPED after 3 tries ($(lines $jsonl)/$target)"; SKIPPED="$SKIPPED $name"; return 1
}

# Other GRF jobs running (another session / Bernard's test)? wait up to 30 min, then go on with fewer.
wait_cores() {
  for i in $(seq 1 30); do
    local n=$(pgrep -f "gfootball|manager\.|mappo\." | wc -l | tr -d ' ')
    [ "$n" -le 2 ] && return 0
    [ $i -eq 1 ] && say "waiting: $n other GRF/python jobs running"
    sleep 60
  done
  say "still busy after 30 min; going on anyway"
}

# Disk: L1 drop smoke folders, L2 drop old screen traces (npz), L3 stop the chain.
clean_disk() {
  local free=$(df -g . | tail -1 | awk '{print $4}')
  [ "$free" -ge 5 ] && return 0
  say "disk low (${free} GB): L1 remove smoke runs"; rm -rf runs/*_smoke* runs/habit_smoke
  free=$(df -g . | tail -1 | awk '{print $4}'); [ "$free" -ge 5 ] && return 0
  say "disk low: L2 remove high_line_screen npz"; rm -rf runs/high_line_screen/npz
  free=$(df -g . | tail -1 | awk '{print $4}'); [ "$free" -ge 2 ] && return 0
  say "disk FULL: L3 stop"; finish; exit 1
}

# Git: L1 commit+push, L2 remove a stale lock / pull --rebase then push, L3 keep it committed locally.
finish() {
  say "finish: commit and push"
  git add upstream/third_party/gfootball_engine/src/onthepitch/player/controller/elizacontroller.cpp \
      manager/habit_check.py manager/style_habit_screen.py ops/night_guard.sh 2>/dev/null
  git add -f runs/habit_check/summary.md runs/habit_check/matches.jsonl \
      runs/style_habit_screen/summary.md runs/style_habit_screen/matches.jsonl ops/local/night_guard.log 2>/dev/null
  local msg="Night guard: style vs habit screens; crosser/through-ball habits v2; skipped:${SKIPPED:- none}"
  if ! git commit -q -m "$msg"; then
    if [ -f .git/index.lock ] && ! pgrep -x git >/dev/null; then rm -f .git/index.lock; fi
    git -C $W rev-parse --git-dir >/dev/null && [ -f "$(git rev-parse --git-dir)/index.lock" ] && ! pgrep -x git >/dev/null && rm -f "$(git rev-parse --git-dir)/index.lock"
    git commit -q -m "$msg" || say "commit: nothing to commit or failed"
  fi
  for i in 1 2 3; do
    git push -q origin attack-run && { say "pushed $(git log --oneline -1)"; return 0; }
    say "push failed (try $i)"; sleep 60
    [ $i -eq 2 ] && git pull -q --rebase origin attack-run
  done
  say "push FAILED 3 times: results are committed locally ($(git log --oneline -1)); push by hand"
}

say "guard start"
# Step 1 is already running from queue_night.sh: wait for that python, then finish it here if needed.
while pgrep -f "manager.style_habit_screen --habits dribbler" >/dev/null; do sleep 60; done
run_step style1 runs/style_habit_screen/matches.jsonl 144 ops/local/engine_habit4 \
  manager.style_habit_screen --habits dribbler quick_counter

# Step 2: build of habits v2. L1 the build already done, L2 rebuild -j 1, L3 skip habits v2.
V2=1
while pgrep -f "make -j" >/dev/null; do sleep 30; done
if ! grep -q "build exit 0" ops/local/build_habit5.log 2>/dev/null; then
  say "build: L2 rebuild -j 1"
  (cd upstream/third_party/gfootball_engine && touch src/onthepitch/player/controller/elizacontroller.cpp && nice -n 19 make -j 1 > ../../../ops/local/build_habit5b.log 2>&1) \
    && say "build: L2 ok" || { say "build: L3 FAILED, skip habits v2"; V2=0; SKIPPED="$SKIPPED build"; }
fi
if [ $V2 -eq 1 ]; then
  mkdir -p ops/local/lib_habit5 ops/local/engine_habit5/gfootball_engine
  cp upstream/third_party/gfootball_engine/libgame.dylib ops/local/lib_habit5/
  (cd ops/local/engine_habit5/gfootball_engine && for f in __init__.py data fonts _gameplayfootball.so; do ln -sfn "$(readlink ../../engine_habit4/gfootball_engine/$f)" $f; done \
    && ln -sfn $W/ops/local/lib_habit5/libgame.dylib libgame.dylib)
  # Step 3: inert. L1 vs habit4, L2 regenerate the trace and compare again, L3 vs style1; else skip v2.
  inert() { PYTHONPATH=upstream:. $PY -m manager.marking_check --compare "$1" ops/local/inert_habit5.npz 2>&1 | tail -1; }
  PYTHONPATH=ops/local/engine_habit5:upstream:. nice -n 19 $PY -m manager.marking_check --inert-trace ops/local/inert_habit5.npz >/dev/null 2>&1
  R=$(inert ops/local/inert_habit4.npz); say "inert L1 vs habit4: $R"
  if [[ "$R" != *identical* ]]; then
    PYTHONPATH=ops/local/engine_habit5:upstream:. nice -n 19 $PY -m manager.marking_check --inert-trace ops/local/inert_habit5.npz >/dev/null 2>&1
    R=$(inert ops/local/inert_habit4.npz); say "inert L2 (fresh trace): $R"
  fi
  if [[ "$R" != *identical* ]]; then R=$(inert ops/local/inert_style1.npz); say "inert L3 vs style1: $R"; fi
  [[ "$R" == *identical* ]] || { say "NOT INERT: skip habits v2"; V2=0; SKIPPED="$SKIPPED inert"; }
fi

if [ $V2 -eq 1 ]; then
  BASE=$(lines runs/habit_check/matches.jsonl)
  run_step habit5 runs/habit_check/matches.jsonl $((BASE + 48 - $(grep -c -E '"arm": "(crosser2|through2)"' runs/habit_check/matches.jsonl))) \
    ops/local/engine_habit5 manager.habit_check --arms none crosser2 through2
  # Step 4 gate: style screen only against habits whose v2 signature moved > 2 SE.
  OK=$($PY - <<'EOF'
import json, numpy as np
rows=[json.loads(l) for l in open("runs/habit_check/matches.jsonl")]
by={}
[by.setdefault(r["seed"],{}).__setitem__(r["arm"],r) for r in rows]
out=[]
for arm,key,name in (("crosser2","crosses","crosser"),("through2","through_passes","through_ball")):
    d=np.array([s[arm][key]-s["none"][key] for s in by.values() if arm in s and "none" in s])
    if len(d)>2 and d.mean()>2*d.std(ddof=1)/np.sqrt(len(d)): out.append(name)
print(" ".join(out))
EOF
)
  say "habits v2 with a signature (> 2 SE): ${OK:-none}"
  if [ -n "$OK" ]; then
    N=$(echo $OK | wc -w | tr -d ' ')
    run_step style2 runs/style_habit_screen/matches.jsonl $((144 + 72 * N)) ops/local/engine_habit5 \
      manager.style_habit_screen --habits $OK
  else
    say "no v2 habit shows its signature: style screen 2 not run (nothing to test against)"
  fi
fi
finish
say "guard end; skipped:${SKIPPED:- none}"
