# Scout: plan (run exactly; STOP on any difference — brief "READ THIS FIRST")

Commands are for zsh/bash on your Mac. `[x.y]` = brief section. Every block is one step.

## Phase 1 — setup (BLOCKER: nothing else runs until step 15 says ALL PASS)

1. Set the Python of the `grf` env: `export PY="$(conda info --base)/envs/grf/bin/python"` [1]
   - see: `$PY -c "import numpy, torch; print('ok')"` prints `ok`
2. Set the folder of your existing clone of the team repo (the one with your `manager-v1` branch): `export REPO=<that folder>` then `cd "$REPO" && git fetch origin`
   - see: `git branch -r | grep -c origin/manager-v1` prints `1`; `git branch -r | grep -c origin/scout` prints `1`
3. `git worktree add --track -b scout ~/projects/rl_scout origin/scout`
   - see: `Preparing worktree (new branch 'scout')`
4. `cd ~/projects/rl_scout && grep code_commit docs/handoff/scout/golden_20001.json && git log --oneline -8`
   - see: the `code_commit` id appears in the `git log` lines
5. `./build.sh` [3.1]
   - see: ends without an error; `ls -la upstream/third_party/gfootball_engine/libgame.dylib` shows the file with today's time
6. `mkdir -p ops/local/lib_scout ops/local/engine_scout/gfootball_engine && cp upstream/third_party/gfootball_engine/libgame.dylib ops/local/lib_scout/`
   - see: `ls ops/local/lib_scout` prints `libgame.dylib`
7. `cd ops/local/engine_scout/gfootball_engine && ln -sfn ~/projects/rl_scout/upstream/third_party/gfootball_engine/__init__.py __init__.py && ln -sfn ~/projects/rl_scout/upstream/third_party/gfootball_engine/data data && ln -sfn ~/projects/rl_scout/upstream/third_party/fonts fonts && ln -sfn ~/projects/rl_scout/ops/local/lib_scout/libgame.dylib libgame.dylib && ln -sfn libgame.dylib _gameplayfootball.so && cd ~/projects/rl_scout`
   - see: `for f in ops/local/engine_scout/gfootball_engine/*; do [ -e "$f" ] || echo BROKEN $f; done` prints nothing; `ls ops/local/engine_scout/gfootball_engine` lists `__init__.py _gameplayfootball.so data fonts libgame.dylib`
8. `pwd` [3.2]
   - see: `/Users/<you>/projects/rl_scout`; run EVERY following command from here
9. `PYTHONPATH=ops/local/engine_scout:upstream:. $PY -c "import gfootball_engine as g, os; print(os.path.dirname(g.__file__))"` [3.1]
   - see: exactly `/Users/<you>/projects/rl_scout/ops/local/engine_scout/gfootball_engine` (anything else = a stale engine: STOP)
10. `PYTHONPATH=ops/local/engine_scout:upstream:. $PY -c "import gfootball, os; print(os.path.dirname(gfootball.__file__))"` [3.1]
    - see: exactly `/Users/<you>/projects/rl_scout/upstream/gfootball` (anything with `site-packages` = the installed old copy: STOP)
11. `git status --short`
    - see: nothing (the build writes only git-ignored files); anything listed = STOP
12. `PYTHONPATH=ops/local/engine_scout:upstream:. nice -n 19 $PY -m manager.scout --seeds 20001 20001 --jobs 6`
    - see: `36 matches to play`, then counts up to `36 of 36 done`; no Traceback; about 2-3 min (an estimate)
13. `PYTHONPATH=upstream:. $PY -m manager.scout_report > /dev/null && ls runs/scout`
    - see: `losses.jsonl  matches.jsonl  report.md`
14. `wc -l runs/scout/matches.jsonl runs/scout/losses.jsonl`
    - see: `36 runs/scout/matches.jsonl`; losses between 700 and 1300 lines (Tejas's Mac: see `losses` in golden_20001.json)
15. `PYTHONPATH=upstream:. $PY -m manager.scout_check --golden; echo exit $?` [3.4]
    - see: every line `PASS`, last lines `ALL PASS` and `exit 0`. Any FAIL (golden included): STOP (brief §5.2).

## Phase 2 — the scout runs (unattended)

16. `mkdir -p ops/local && nohup caffeinate -i -s bash ops/scout_loop.sh 20002 20200 > ops/local/scout_loop.log 2>&1 &`
    - see: `cat ops/local/scout_loop.log` shows `block 20002-20011 start`
17. After about 15 min (an estimate): `tail -3 ops/local/scout_loop.log`
    - see: `block 20002-20011 done: 396 matches, checks ALL PASS`
18. Any time: `tail -3 ops/local/scout_loop.log; wc -l < runs/scout/matches.jsonl`
    - see: blocks advancing; a line with `STOP` = STOP (brief §5.2; attach `ops/local/scout_check.txt` or the last 40 lines of `ops/local/scout_play.log`)
19. When the log ends with `loop end`: `wc -l < runs/scout/matches.jsonl`
    - see: `7200`

## Phase 3 — report

20. `PYTHONPATH=upstream:. $PY -m manager.scout_report > /dev/null && PYTHONPATH=upstream:. $PY -m manager.scout_check; echo exit $?`
    - see: `ALL PASS`, `exit 0`
21. Write `docs/scout/REPORT.md` exactly as brief §5.1 (copy tables from `runs/scout/report.md`; every number with its section)
    - see: 5 sections in the brief's order
22. `git status --short`
    - see: only `docs/scout/REPORT.md` (and nothing under `manager/`, `ops/` except ignored files). Anything else changed: STOP.
23. `git add docs/scout/REPORT.md && git add -f runs/scout/report.md runs/scout/matches.jsonl`
24. `git commit -m "Scout: seeds 20001-20200 (7200 matches), report"` (no other lines)
25. `git push origin scout`
    - see: `scout -> scout`

## What each phase produces
- Phase 1: the engine pin `ops/local/engine_scout`; the two path lines; 36 golden matches; `ALL PASS` with `--golden`.
- Phase 2: `runs/scout/matches.jsonl` (7200 rows), `losses.jsonl`, `report.md`, refreshed every block.
- Phase 3: `docs/scout/REPORT.md` and the report files on branch `scout`.

## Pass / fail
- Phase 1 passes only with the exact paths in steps 9-10, nothing in step 11, and `ALL PASS` + `exit 0` (step 15). The golden check is the engine test: 36 matches identical to Tejas's Mac, crosser included.
- Phase 2 passes when the log reaches `loop end` with no `STOP` line.
- P1 / P2 / control: brief §4 (Tejas's call).

## Where the plan stops itself
- Steps 9-10 another path, step 11 anything listed, or step 15 any FAIL: STOP; nothing in phase 2 runs.
- Any `STOP` line in the loop log: STOP; do not restart until Tejas answers.

## What could eat the time
- `./build.sh` problems (CMake picking a non-conda Python: build.sh sets the paths; if it fails, STOP).
- Golden mismatch from a machine difference (brief §3.4): a STOP, not a fix.
- Running from the wrong folder (brief §3.2: it happened on 2026-12-09).

## Deliberately NOT in it
- No code changes, no new measures, no other seeds, no other styles or habits, no plots.
- No interpretation beyond one "reading" sentence per habit: Tejas designs the counter-styles.
