# Plan: strength-gap test, wide band

Section numbers in [ ] point to `brief.md`.

## Phase 1: setup (BLOCKER: don't start the run until step 6 passes)

1. `cd <your clone of rl_proj>`
2. `git fetch origin && git checkout -b strength_low origin/ppo`
   - see: `Switched to a new branch 'strength_low'`
3. `./build.sh` [3.2]
   - see: ends with `Installed into .../envs/grf (Python 3.10)`
4. `PYTHONPATH=upstream:. python -c "import gfootball; print(gfootball.__file__)"` [3.1]
   - see: a path ending in `upstream/gfootball/__init__.py` inside your clone
5. `shasum -a 256 -c runs/strength_gap_low/frozen.sha256` [3.5]
   - see: four lines ending `OK`
6. `PYTHONPATH=upstream:. python -c "from manager.ai_env import play_fixed; print(play_fixed(7999, 'compact', our_difficulty=0.5, their_difficulty=0.95)['levels'])"` [3.3]
   - see: `[0.5, 0.95]` after about 20-60 s (an estimate)
   - **pass check: exactly that. If not, stop and report.**

## Phase 2: run

7. `caffeinate -i env PYTHONPATH=upstream:. python -m manager.strength_test_low main --jobs <cores>` [2, 3.6]
   - see: `840 matches to play`, then `50/840`, `100/840`, …; ends by printing the GD table
8. `head -3 runs/strength_gap_low/matches.jsonl` [3.3]
   - see: `"levels"` matches `"level"` (−0.45 → `[0.5, 0.95]`, 0.0 → `[0.725, 0.725]`, …)
9. `caffeinate -i env PYTHONPATH=upstream:. python -m manager.strength_test_low sealed --jobs <cores>` [2]
   - see: `N matches to play` (0 if one style was best at every gap), then the table and a `Verdict:` line
10. `shasum -a 256 -c runs/strength_gap_low/frozen.sha256` [3.5]
    - see: four `OK`

## Phase 3: report

11. `git add -f runs/strength_gap_low/summary.md runs/strength_gap_low/matches.jsonl` [5]
12. `git commit -m "Strength-gap test, wide band: result"` [3.8]
    - see: commit made, no attribution lines
13. `git push -u origin strength_low`
    - see: pushed
14. Group message: the `Verdict:` line and the run time [5]

## What each phase produces

- Phase 1: a working build where levels reach the engine.
- Phase 2: 840 (+ up to 240 sealed) matches and `summary.md` with the verdict.
- Phase 3: the result on `strength_low`.

## Pass and fail

- Sanity: GD rises from gap −0.45 to +0.45. If flat: the levels don't reach the engine; stop.
- PASS: some gap's best style beats the overall best on sealed seeds by > 2 SE.
- FAIL: one style is best at every gap (still a useful result).

## Where the plan stops itself

- Step 6 fails: stop and report.
- Step 9 prints `0 matches to play`: one style won every gap; the verdict is FAIL, go to step 11.

## What could eat the time

- The old gfootball imported (step 4).
- A stale engine build (step 3).
- The Mac sleeping mid-run (use `caffeinate`; reruns resume).
- Time per match on your machine is unknown until step 7 prints (22.4 s per match on one core of
  the main Mac, measured).

## Deliberately not in it

- Any code change or training.
- The strong band (0.65-1.0): running on the main Mac.
- The scout job (separate brief, `docs/handoff/scout_ai/`).
