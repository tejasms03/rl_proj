# Plan: keeper sweep + 1v1 rush test

Section numbers in [ ] point to `brief.md`.

## Phase 1: setup (BLOCKER: nothing else is worth running until step 7 passes)

1. `cd <your clone of rl_proj>`
2. `git fetch origin && git checkout sweep_rush && git pull` [2]
   - see: on branch `sweep_rush`; `ls manager/sweep_full.py runs/sweep_full/PREREGISTERED.md` lists both
3. `./build.sh` [3.2]
   - see: ends with `Installed into .../envs/grf (Python 3.10)`
4. `PYTHONPATH=upstream:. python -c "import gfootball; print(gfootball.__file__)"` [3.1]
   - see: a path ending in `upstream/gfootball/__init__.py` inside your clone
5. `shasum -a 256 -c runs/sweep_full/frozen.sha256` [3.5]
   - see: 4 lines, all `OK`
6. `git status --short models/` [3.4]
   - see: nothing printed
7. One rush-on match, to see the rule fire [3.3]:
   `PYTHONPATH=upstream:. python -c "from manager.sweep import _play; print(_play((8001, 'press_high', True, True)))"`
   - see: a dict with `"rushes"` ≥ 1 or `"sweeps"` ≥ 1, and the time it took (note it)
   - **pass check: the rule fired. If both are 0, try seed 8002; if still 0, stop and report.**
7b. One engine-keeper match: `PYTHONPATH=upstream:. python -c "from manager.sweep_full import _play_engine; print(_play_engine(8001, 'press_high'))"`
   - see: a dict with `"engine": True`; here it took 26 s on one core (measured)

## Phase 2: run

8. `PYTHONPATH=upstream:. python -m manager.sweep_full play --jobs <your free cores>` [2, 3.9]
   - see: `672 matches to play`, then `16/672`, `32/672`, ...; at the end the table and four
     `Q1/Q2 ...` / `Q3/Q4 ...` lines
9. If interrupted: rerun step 8 [2]
   - see: a smaller `N matches to play`
10. `wc -l runs/sweep_full/matches.jsonl`
    - see: `672`
11. Read `runs/sweep_full/summary.md` [3.3]
    - see: `rushes` > 0 and `sweeps` about 1-4 for every style; `n` = 32 everywhere
12. Only if a `beats compact` line says `PASS, run sealed`:
    `PYTHONPATH=upstream:. python -m manager.sweep_full sealed --jobs <your free cores>` [4]
    - see: `672 matches to play`, then `runs/sweep_full/sealed_summary.md`

## Phase 3: report

13. Append a `## Notes` section to `summary.md`: time per match, warnings, your keeper read (as proposals) [5]
14. `shasum -a 256 -c runs/sweep_full/frozen.sha256` [3.5]
    - see: all `OK`
15. `git add -f runs/sweep_full/summary.md` (plus `runs/sweep_full/sealed_summary.md` if step 12 ran) [3.8]
16. `git commit -m "Sweep + rush test: result" && git push origin sweep_rush`
    - see: pushed; `git show --stat HEAD` has no `matches.jsonl`

## What each phase produces

- Phase 1: a build where the rule visibly fires.
- Phase 2: 672 paired matches and `summary.md` with Q1-Q4 verdicts.
- Phase 3: the result on `sweep_rush`.

## Pass and fail

- Q1 PASS: goals against lower by > 2 SE for ≥ 1 style, none higher by > 2 SE.
- Q2 PASS: some style beats compact by > 2 SE with the rule on, and again on sealed seeds.
- Q3 / Q4: the same for the engine keeper.

## Where the plan stops itself

- Step 7 fails: stop; the rule isn't reaching the engine.
- Step 11 shows `rushes/match` 0 everywhere: stop and report a bug.
- Q2 and Q4 both FAIL: skip step 12.

## What could eat the time (seen before in this project)

- Old installed gfootball imported (3.1): looks like "nothing changes".
- Stale engine build after checkout (3.2).
- zsh not splitting a command held in a variable: type commands out, or use a bash script.
- Time per match: 448 matches took about 70 min on 4 cores of the main Mac (measured), so 672 is
  about 105 min (an estimate); on your machine an estimate until step 7.

## Deliberately not in it

- Changing the rule's constants (propose them in Notes instead).
- Training anything, or changing keeper v3.
- Re-enabling the engine's disabled run-to-ball keeper code (it calls a function that doesn't exist; new C++ work, only if Q3 passes).
- Comparing with the main Mac's `runs/sweep` data (different machine).
