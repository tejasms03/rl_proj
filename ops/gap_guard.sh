#!/usr/bin/env bash
# Strength-gap screen guard (2026-12-08). Same fallback layers as ops/night_guard.sh
# (docs/levers/CONTINGENCY_2026-12-08.md rows 1-4, 8-11). Log: ops/local/gap_guard.log
W=/Users/tejas_sriganesh/projects/rl_marking; PY=/Users/tejas_sriganesh/miniconda3/envs/grf/bin/python
cd $W || exit 1
say() { echo "$(date '+%m-%d %H:%M') $*"; }
count() { cat runs/style_gap_screen/weaker/matches.jsonl runs/style_gap_screen/stronger/matches.jsonl 2>/dev/null | wc -l | tr -d ' '; }
TARGET=432; SKIPPED=""
say "guard start"
while pgrep -f "style_habit_screen --habits through_ball" >/dev/null; do sleep 30; done
say "through-ball style screen finished; starting the gap screen"
for jobs in 6 3 1; do
  [ "$(count)" -ge $TARGET ] && break
  n=$(pgrep -f "gfootball|manager\.|mappo\." | wc -l | tr -d ' ')
  if [ "$n" -gt 2 ]; then say "waiting: $n other GRF/python jobs running"; for i in $(seq 1 30); do sleep 60; [ "$(pgrep -f "gfootball|manager\.|mappo\." | wc -l | tr -d ' ')" -le 2 ] && break; done; fi
  say "gap: try with --jobs $jobs ($(count)/$TARGET done)"
  PYTHONPATH=ops/local/engine_habit5:upstream:. nice -n 19 $PY -m manager.style_gap_screen --jobs $jobs >> ops/local/night_gap.log 2>&1 &
  pid=$!; last=$(count); quiet=0
  while kill -0 $pid 2>/dev/null; do
    sleep 60; now=$(count)
    if [ "$now" -gt "$last" ]; then last=$now; quiet=0; else quiet=$((quiet+1)); fi
    if [ $quiet -ge 25 ]; then say "gap: STALLED ($quiet min without a new match) -> kill and retry"; pkill -P $pid; kill $pid; sleep 5; pkill -9 -P $pid; kill -9 $pid; break; fi
  done
  wait $pid 2>/dev/null; rc=$?
  [ "$(count)" -ge $TARGET ] && { say "gap: complete ($(count)/$TARGET, exit $rc)"; break; }
  say "gap: incomplete ($(count)/$TARGET, exit $rc); last error: $(grep -h -E 'Error|Traceback' ops/local/night_gap.log | tail -1 | cut -c1-150)"
  [ $jobs -eq 1 ] && { say "gap: SKIPPED after 3 tries ($(count)/$TARGET)"; SKIPPED="gap"; }
done
$PY -c "import manager.style_gap_screen as g; open('runs/style_gap_screen/summary.md','w').write(g.summarise()+'\n')" 2>> ops/local/night_gap.log
say "finish: commit and push"
git add manager/style_gap_screen.py ops/gap_guard.sh 2>/dev/null
git add -f runs/style_gap_screen/summary.md runs/style_gap_screen/weaker/matches.jsonl runs/style_gap_screen/stronger/matches.jsonl runs/style_habit_screen/summary.md runs/style_habit_screen/matches.jsonl ops/local/gap_guard.log 2>/dev/null
git commit -q -m "Strength-gap screen: styles x habits x gap (weaker / stronger); skipped: ${SKIPPED:-none}" || { [ -f .git/index.lock ] && ! pgrep -x git >/dev/null && rm -f .git/index.lock; git commit -q -m "Strength-gap screen" || say "commit: nothing to commit or failed"; }
for i in 1 2 3; do
  git push -q origin attack-run && { say "pushed $(git log --oneline -1)"; break; }
  say "push failed (try $i)"; sleep 60; [ $i -eq 2 ] && git pull -q --rebase origin attack-run
  [ $i -eq 3 ] && say "push FAILED 3 times: results are committed locally; push by hand"
done
say "guard end; skipped: ${SKIPPED:-none}"
