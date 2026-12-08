# Plan: scout on the hard-AI team

Section numbers in [ ] point to `brief.md`.

## Phase 1: setup (BLOCKER: nothing else is worth running until step 7 passes)

1. `cd <your clone of rl_proj>` [1]
2. `git fetch origin && git checkout scouting && git pull` [1]
   - see: on branch `scouting`, last commit `0695835` (or later)
3. `git merge origin/ppo` [1]
   - see: merge completes with no conflicts (checked 2026-12-07)
4. `./build.sh` [3.2]
   - see: ends with `Installed into .../envs/grf (Python 3.10)`
5. `PYTHONPATH=upstream:. python -c "import gfootball; print(gfootball.__file__)"` [3.1]
   - see: a path ending in `upstream/gfootball/__init__.py` inside your clone
6. `PYTHONPATH=upstream:. python -m pytest -q tests/test_scouting.py` [2.3]
   - see: all passed
7. One match per style, shape check (a short script, run with bash) [3.2, 3.3]: subclass
   `AIManagerEnv` so `_track(raw)` also calls `scout.update(raw)` (the same class step 11 needs);
   for `narrow`, `wide`, `deep_block`, `default`: `env = ScoutedEnv(seed=5999, opponent=style)`,
   `env.reset(seed=5999)`, step with compact (`{"tactic": np.array([NAMES.index("compact")])}`) to the
   end, collecting `scout.features()` every 300 steps; print the match means of `their_width_def`
   and `their_height_def`.
   - see: width narrow < wide; height deep_block < default (expect about 36 vs 47 m)
   - **pass check: both directions right. If not, stop and report: the build or the frame is wrong.**

## Phase 2: code

8. In `manager/scouting.py` add `DANGER_K`, `DANGER_NAMES`, per-step danger bookkeeping in
   `update()`, and `danger()` [2.1]
9. Add the `danger()` unit tests to `tests/test_scouting.py` [2.3, 3.8, 3.10]
10. `PYTHONPATH=upstream:. python -m pytest -q tests/test_scouting.py`
    - see: all passed, including the new ones
11. Write `manager/readability_ai.py` (`ScoutedEnv`, `record`, `fit`, danger checks) [2.2]
12. Extend the leak grep to `sides\[1\]|plan|sampler|info|their|opponent|ai_env` [3.6]
13. `grep -n "SEED0" manager/readability_ai.py` [3.4]
    - see: `SEED0 = 5001`
14. Smoke: `PYTHONPATH=upstream:. python -m manager.readability_ai record --matches-per-style 1 --jobs 2 --out runs/readability_ai_smoke`
    - see: 7 lines, one per style, each with about 10 windows, most valid; JSON has `danger` per window
15. `rm -r runs/readability_ai_smoke`

## Phase 3: pre-register, record, fit

16. Write `runs/readability_ai/PREREGISTERED.md` from brief section 4, with the date [2.4, 3.11]
17. `git add -f runs/readability_ai/PREREGISTERED.md manager/scouting.py manager/readability_ai.py tests/test_scouting.py && git commit -m "Scout on the AI team: danger readout, readability test, pre-registration"`
    - see: commit made; no attribution lines in the message [3.12]
18. `PYTHONPATH=upstream:. python -m manager.readability_ai record --matches-per-style 20 --jobs <your cores> --out runs/readability_ai`
    - see: `140 matches to play`, then one line per match; reruns skip finished seeds
19. `PYTHONPATH=upstream:. python -m manager.readability_ai fit --data runs/readability_ai`
    - see: `runs/readability_ai/REPORT.md` written; pass marks table first
20. Only if marks 2 and 3 both fail: steps 18-19 with `--window 600 --out runs/readability_ai_600` [4]

## Phase 4: report

21. Fill in REPORT.md's hand-written parts (time per match, changes from the brief) [5]
22. `git add -f runs/readability_ai/REPORT.md && git commit -m "Scout readability on the AI team: result" && git push origin scouting`
    - see: pushed; `matches.jsonl` NOT in the commit (`git show --stat HEAD`)
23. Group message (3 lines) and your team-log `tried` entry [5]

## What each phase produces

- Phase 1: a working build where the 7 styles visibly change the opponent's shape.
- Phase 2: `danger()` and `readability_ai.py`, tested.
- Phase 3: 140 recorded matches and REPORT.md with 5 scored pass marks.
- Phase 4: the result on `scouting`.

## Pass and fail

- Mark 1 (shuffled labels near 14.3%) fails: the test is broken; nothing else counts.
- Marks 2/3: whether the opponent's style can be read in 30 s (else 60 s).
- Marks 4/5: whether "their #1 danger player" is a stable, sensible target for marking.

## Where the plan stops itself

- Step 7 fails: stop. Styles don't reach the engine or the frame is wrong.
- Step 19, mark 1 fails: stop and report, don't tune.
- Marks 2-3 pass at 300 steps: skip step 20.

## What could eat the time (seen before in this project)

- An old installed gfootball being imported (3.1): looks like "nothing is readable".
- A stale engine build after merging (3.2).
- zsh not splitting command variables (3.13): a run that silently does nothing.
- One match takes 22.4 s on one core of the main Mac (measured); on your machine, 140 matches at
  your core count is an estimate until step 14 shows the time per match.

## Deliberately not in it

- Connecting the scout to the manager (waits for the manager's first version).
- Changing our side's style during the test (we play compact, as the manager does).
- Any change to `manager/ai_env.py`, the styles, or the engine.
- Training anything.
