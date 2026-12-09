#!/usr/bin/env bash
# Scout loop (2026-12-09): blocks of 10 seeds (360 matches) from FIRST up to LAST; after each block: report + checks.
# Stops on the first error or FAIL. Restart with the same command: finished matches are skipped.
#   nohup caffeinate -i -s bash ops/scout_loop.sh 20001 20200 > ops/local/scout_loop.log 2>&1 &
set -u
FIRST=${1:?first seed}; LAST=${2:?last seed}
cd "$(dirname "$0")/.."
PY=${PY:-$HOME/miniconda3/envs/grf/bin/python}
E=ops/local/engine_scout
[ -d "$E" ] || { echo "$(date '+%H:%M') STOP: $E missing (plan steps 5-9)"; exit 1; }
for ((s=FIRST; s<=LAST; s+=10)); do
  e=$((s+9)); [ $e -gt $LAST ] && e=$LAST
  echo "$(date '+%H:%M') block $s-$e start"
  PYTHONPATH=$E:upstream:. nice -n 19 $PY -m manager.scout --seeds $s $e --jobs 6 >> ops/local/scout_play.log 2>&1 \
    || { echo "$(date '+%H:%M') STOP: manager.scout exited with an error (see ops/local/scout_play.log)"; exit 1; }
  PYTHONPATH=upstream:. $PY -m manager.scout_report > /dev/null 2>> ops/local/scout_play.log \
    || { echo "$(date '+%H:%M') STOP: manager.scout_report failed"; exit 1; }
  PYTHONPATH=upstream:. $PY -m manager.scout_check > ops/local/scout_check.txt 2>&1 \
    || { echo "$(date '+%H:%M') STOP: manager.scout_check FAIL (see ops/local/scout_check.txt)"; exit 1; }
  echo "$(date '+%H:%M') block $s-$e done: $(wc -l < runs/scout/matches.jsonl) matches, checks ALL PASS"
done
echo "$(date '+%H:%M') loop end"
