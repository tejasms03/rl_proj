#!/usr/bin/env bash
# 2026-12-09: gegen / gegen2 vs GRF's own AI at hard (0.95 v 0.95), 600 counted matches. Start only when Tejas asks.
NAME=vsai; source ops/guardlib.sh
say "guard start (waits for the style search)"
while pgrep -f "ops/mv2s_guard.sh" >/dev/null; do sleep 60; done
shasum -a 256 -c runs/vs_plain_ai_test/frozen.sha256 >/dev/null 2>&1 \
  && say "frozen: pass marks and script unchanged" || { say "GATE FAIL: frozen.sha256 does not match; nothing run"; guard_end; exit 1; }
run_step test 600 ops/local/engine_habit8 runs/vs_plain_ai_test/matches.jsonl manager.vs_plain_ai_test
[ -f runs/vs_plain_ai_test/summary.md ] && say "verdict: $(grep -c 'PASS 🟢' runs/vs_plain_ai_test/summary.md) passes written" || say "GATE FAIL: no summary.md"
git add manager/vs_plain_ai_test.py ops/vsai_guard.sh ops/pipelines/vsai.steps
git add -f runs/vs_plain_ai_test/PREREGISTERED.md runs/vs_plain_ai_test/frozen.sha256 runs/vs_plain_ai_test/summary.md runs/vs_plain_ai_test/matches.jsonl ops/local/vsai_guard.log 2>/dev/null
commit_push "vs plain AI test: gegen / gegen2 vs GRF's own AI at hard, 200 seeds, verdicts"
guard_end
