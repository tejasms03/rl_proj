#!/usr/bin/env bash
# Safety net (2026-12-08): after chain.sh and situ.sh end, retry a crashed runner x style run once
# (it resumes from matches.jsonl), commit any result left uncommitted, push with retries.
S=/Users/tejas_sriganesh/projects/rl_marking/ops/local; W=/Users/tejas_sriganesh/projects/rl_marking; cd $W
log() { echo "[$(date '+%H:%M:%S')] $*"; }
while pgrep -f "scratchpad/chain.sh|scratchpad/situ.sh" > /dev/null; do sleep 60; done
log "chain and situ ended"
if [ ! -f runs/runner_style/summary.md ] && [ -f $S/runner_style.ready ]; then
  log "runner x style has no summary: retrying once (resumes)"
  caffeinate -i -s $S/next.sh >> $S/next_retry.log 2>&1; log "retry exit $?"
fi
if [ ! -f runs/situations/cb_mindset/summary.md ]; then
  log "situation replay has no summary: retrying once (resumes)"
  caffeinate -i -s $S/situ.sh >> $S/situ_retry.log 2>&1; log "situ retry exit $?"
fi
for f in runs/runner_style/summary.md runs/runner_style/matches.jsonl runs/situations/cb_mindset/summary.md runs/situations/cb_mindset/situations.jsonl; do
  [ -f $f ] && git add -f $f
done
for i in 1 2 3; do rm -f .git/index.lock 2>/dev/null; git diff --cached --quiet && break; git commit -q -m "Results left uncommitted by the chain (finalise.sh)" && break; sleep 10; done
for i in 1 2 3 4 5; do git push -q origin HEAD && { log pushed; break; }; sleep 60; done
log "FINALISE DONE"
