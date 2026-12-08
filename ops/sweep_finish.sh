#!/bin/bash
# Wait for the sweeping test to finish, then write its summary and commit it (no push).
cd ~/projects/rl_ppo
while pgrep -f "manager.sweep test" >/dev/null; do sleep 60; done
export PYTHONPATH=upstream:.
~/miniconda3/envs/grf/bin/python -W ignore -m manager.sweep report > runs/sweep/report.log 2>&1
git add -f runs/sweep/summary.md && git commit -qm "Sweeping rule test: result" && echo committed >> runs/sweep/report.log
