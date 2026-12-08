#!/bin/bash
# What's running for the manager work on branch ppo, and how far it got.
cd ~/projects/rl_ppo
echo "sweep test: $(wc -l < runs/sweep/matches.jsonl 2>/dev/null || echo 0)/448 matches; running: $(pgrep -f 'manager.sweep test' >/dev/null && echo yes || echo no)"
[ -f runs/sweep/summary.md ] && echo "summary: runs/sweep/summary.md"
echo "cores in use by GRF workers: $(ps -eo args | grep -c '[s]pawn_main')"
