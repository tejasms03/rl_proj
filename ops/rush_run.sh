#!/bin/bash
# Sweep + 1v1 rush test, then commit the summary (no push). Rerun to resume.
cd ~/projects/rl_ppo
export PYTHONPATH=upstream:.
caffeinate -i ~/miniconda3/envs/grf/bin/python -W ignore -m manager.sweep rush --jobs 4 > runs/sweep_rush/run.log 2>&1 \
  && git add -f runs/sweep_rush/summary.md && git commit -qm "Sweep + 1v1 rush test: result"
