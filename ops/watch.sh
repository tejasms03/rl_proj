#!/usr/bin/env bash
# Live view of an unattended pipeline (read-only). Steps: ops/pipelines/<name>.steps
#   bash ops/watch.sh <name>          one look
#   bash ops/watch.sh <name> --live   refresh every 30 s (Ctrl-C stops the view, not the run)
#   bash ops/watch.sh                 list pipelines
# .steps format, one step per line:  label | files glob counted by lines (or "log:<phrase>") | total
cd /Users/tejas_sriganesh/projects/rl_marking || exit 1
[ -z "$1" ] && { echo "pipelines:"; ls ops/pipelines/*.steps 2>/dev/null | sed 's#.*/##; s#\.steps##; s#^#  #'; exit 0; }
N=$1; S=ops/pipelines/$N.steps; L=ops/local/${N}_guard.log
[ -f "$L" ] || { for d in /Users/tejas_sriganesh/projects/rl_*; do [ -f "$d/ops/local/${N}_guard.log" ] && L=$d/ops/local/${N}_guard.log; done; }  # guard run in another checkout
[ -f "$S" ] || { echo "no $S"; exit 1; }
bar() { local d=$1 t=$2 w=30; [ "$t" -le 0 ] && t=1; [ "$d" -gt "$t" ] && d=$t; local f=$((d*w/t))
  printf "[%s%s] %3d%%  %d of %d" "$(printf '%*s' $f '' | tr ' ' '#')" "$(printf '%*s' $((w-f)) '' | tr ' ' '.')" $((d*100/t)) $d $t; }
show() {
  clear 2>/dev/null; echo "PIPELINE $N   $(date '+%H:%M:%S')"
  if pgrep -f "ops/${N}_guard.sh" >/dev/null; then echo "status: RUNNING"
  elif grep -q "guard end" $L 2>/dev/null; then echo "status: FINISHED ($(grep 'guard end' $L | tail -1 | cut -c13-))"
  else echo "status: NOT RUNNING, not finished -> restart (resumes): nohup caffeinate -i -s bash ops/${N}_guard.sh >> $L 2>&1 &"; fi
  echo; local i=0
  while IFS='|' read -r label src total; do
    label=$(echo $label); src=$(echo $src); total=$(echo $total); [ -z "$label" ] && continue; i=$((i+1))
    printf "%2d. %-38s " $i "$label"
    if [[ "$src" == log:* ]]; then grep -q "${src#log:}" $L 2>/dev/null && echo "done" || echo "waiting"
    else bar "$(cat $src 2>/dev/null | wc -l | tr -d ' ')" "$total"; echo; fi
  done < $S
  echo; echo "contingency layers used (rows: ops/pipelines/CONTINGENCY.md):"
  local out; out=$(awk '
    /incomplete \(/        { e=$0; sub(/.*last error: /,"",e); print "  CONT 1.x  " $3 " stopped early (" (e==""?"no error text":e) ")"; next }
    /STALLED/               { print "  CONT 2.x  " $3 " no new match for 25 min -> killed, retrying"; next }
    /try with --jobs 3/     { print "  CONT 1-2.2  " $3 " retry with 3 jobs"; next }
    /try with --jobs 1/     { print "  CONT 1-2.3  " $3 " retry with 1 job"; next }
    /SKIPPED after 3 tries/ { print "  CONT 1-2.3  " $3 " SKIPPED after 3 tries (other steps go on)"; next }
    /waiting: .* other/     { print "  CONT 4.1  other jobs on the cores -> waiting up to 30 min"; next }
    /still busy/            { print "  CONT 4.2  cores still busy -> going on at low priority"; next }
    /build: L2 rebuild/     { print "  CONT 5.2  engine build failed -> rebuilding on 1 core"; next }
    /build: L3/             { print "  CONT 5.3  rebuild failed -> engine steps SKIPPED"; next }
    /inert L1/ && !/identical/ { print "  CONT 6.1  new engine changed ordinary matches vs the reference"; next }
    /inert L2/              { print "  CONT 6.2  fresh reference trace: " ($0 ~ /identical/ ? "identical, OK" : "still different"); next }
    /inert L3/              { print "  CONT 6.3  older reference: " ($0 ~ /identical/ ? "identical, OK" : "still different"); next }
    /NOT INERT/             { print "  CONT 6.3  NOT INERT -> engine steps SKIPPED"; next }
    /GATE FAIL/             { e=$0; sub(/.*GATE FAIL: /,"",e); print "  CONT 7.x  gate not met -> dependent step not run (" e ")"; next }
    /disk low.*L1/          { print "  CONT 8.1  disk low -> deleted smoke folders"; next }
    /disk low.*L2/          { print "  CONT 8.2  disk low -> deleted old match files"; next }
    /disk FULL/             { print "  CONT 8.3  disk full -> committed and STOPPED"; next }
    /commit: nothing/       { print "  CONT 9.2  commit: nothing to commit or failed"; next }
    /push failed \(try 1\)/ { print "  CONT 10.1  push failed -> retry in 60 s"; next }
    /push failed \(try 2\)/ { print "  CONT 10.2  push failed again -> pull --rebase, then push"; next }
    /push FAILED/           { print "  CONT 10.3  results committed locally -> PUSH BY HAND"; next }
  ' $L 2>/dev/null)
  if ! pgrep -f "ops/${N}_guard.sh" >/dev/null && ! grep -q "guard end" $L 2>/dev/null && [ -f $L ]; then
    out="$out
  CONT 11.1  guard stopped before the end -> finished matches kept; restart with the command above"; fi
  [ -z "$out" ] && echo "  none (everything on plan)" || echo "$out"
  echo; echo "last log lines:"; tail -4 $L 2>/dev/null | sed 's/^/  /'
}
if [ "$2" = "--live" ]; then while true; do show; sleep 30; done; else show; fi
