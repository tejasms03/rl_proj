#!/bin/bash
# Paused 2026-12-08 at Tejas's request: wait until no other GRF Python job is running on this Mac
# (two checks 2 min apart), then resume the rush test (finished matches are skipped).
cd ~/projects/rl_ppo
busy() { pgrep -f "envs/grf/bin/python" >/dev/null; }
while true; do
  if ! busy; then sleep 120; busy || break; fi
  sleep 120
done
exec ops/rush_run.sh
