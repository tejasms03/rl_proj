#!/bin/sh
# Unattended chain (2026-12-08 night). Log: ops/local/queue_night.log
cd /Users/tejas_sriganesh/projects/rl_marking
PY=/Users/tejas_sriganesh/miniconda3/envs/grf/bin/python
say() { echo "$(date '+%H:%M') $*"; }
say "start"
(cd upstream/third_party/gfootball_engine && nice -n 19 make -j 2 > ../../../ops/local/build_habit5.log 2>&1; echo "build exit $?" >> ../../../ops/local/build_habit5.log) &
BUILD=$!
say "1. style screen vs dribbler, quick_counter (engine_habit4)"
PYTHONPATH=ops/local/engine_habit4:upstream:. nice -n 19 $PY -m manager.style_habit_screen --habits dribbler quick_counter --jobs 6 > ops/local/style_screen1.log 2>&1
say "1 done exit $?"
wait $BUILD
tail -1 ops/local/build_habit5.log
grep -q "build exit 0" ops/local/build_habit5.log || { say "BUILD FAILED, stop"; exit 1; }
mkdir -p ops/local/lib_habit5 ops/local/engine_habit5/gfootball_engine
cp upstream/third_party/gfootball_engine/libgame.dylib ops/local/lib_habit5/
cd ops/local/engine_habit5/gfootball_engine
for f in __init__.py data fonts _gameplayfootball.so; do ln -sf "$(readlink ../../engine_habit4/gfootball_engine/$f)" $f; done
ln -sf /Users/tejas_sriganesh/projects/rl_marking/ops/local/lib_habit5/libgame.dylib libgame.dylib
cd /Users/tejas_sriganesh/projects/rl_marking
say "2. inert check habit5 vs habit4"
PYTHONPATH=ops/local/engine_habit5:upstream:. nice -n 19 $PY -m manager.marking_check --inert-trace ops/local/inert_habit5.npz > /dev/null 2>&1
R=$(PYTHONPATH=upstream:. $PY -m manager.marking_check --compare ops/local/inert_habit4.npz ops/local/inert_habit5.npz 2>&1 | tail -1)
say "inert: $R"
case "$R" in *identical*) ;; *) say "NOT INERT, stop"; exit 1;; esac
say "3. habit v2 signature screen: crosser2, through2"
PYTHONPATH=ops/local/engine_habit5:upstream:. nice -n 19 $PY -m manager.habit_check --arms none crosser2 through2 --jobs 6 > ops/local/habit5_screen.log 2>&1
say "3 done exit $?"
say "4. style screen vs crosser, through_ball (engine_habit5)"
PYTHONPATH=ops/local/engine_habit5:upstream:. nice -n 19 $PY -m manager.style_habit_screen --habits crosser through_ball --jobs 6 > ops/local/style_screen2.log 2>&1
say "4 done exit $?"
git add upstream/third_party/gfootball_engine/src/onthepitch/player/controller/elizacontroller.cpp manager/habit_check.py manager/style_habit_screen.py
git add -f runs/habit_check/summary.md runs/habit_check/matches.jsonl runs/style_habit_screen/summary.md runs/style_habit_screen/matches.jsonl
git commit -q -m "Night chain: style vs habit screen (4 habits); crosser and through-ball habits v2 (tactical filter bypass, weight 0.6), inert, signature screen"
git push -q origin attack-run
say "committed $(git log --oneline -1)"
say "end"
