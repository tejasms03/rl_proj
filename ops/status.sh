#!/usr/bin/env bash
# One-look status of the unattended runs (2026-12-08). Read-only.
W=/Users/tejas_sriganesh/projects/rl_marking; T=/private/tmp/claude-501/s/773808948379/scratchpad
cd $W; date
echo "== processes"; pgrep -fl "chain.sh|next.sh|situ.sh|finalise.sh|runner_style_test|situation_replay|manager.sweep" | cut -c1-120 || echo "none"
echo "== runner x style: $(wc -l < runs/runner_style/matches.jsonl 2>/dev/null || echo 0) of 1344 main matches (+ sealed re-checks if any)"
echo "== situation replay: $(wc -l < runs/situations/cb_mindset/situations.jsonl 2>/dev/null || echo 0) situations (seeds 4801-4830)"
for f in runs/situations/cb_mindset/summary.md runs/runner_style/summary.md; do [ -f $f ] && { echo "== $f"; sed -n 1,25p $f; }; done
echo "== logs (temp folder, may be gone after reboot)"; for f in chain.log situ_chain.log finalise.log; do [ -f $T/$f ] && { echo "-- $f"; tail -3 $T/$f; }; done
echo "== git"; git log --oneline -3; git status --short | head; echo "unpushed: $(git log --oneline origin/attack-run..HEAD 2>/dev/null | wc -l)"
