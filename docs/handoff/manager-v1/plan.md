# Plan: manager v1 (Aniketh)

Brief: `brief.md` (section numbers in [ ]). Run everything from the repo root of your clone.
`PY` below = your `grf` conda env's python (e.g. `~/miniconda3/envs/grf/bin/python`).
On Linux the engine library is `libgame.so`, on macOS `libgame.dylib`: use yours where `libgame.*` appears.

## Phase 1: set up and the switch check (BLOCKER) [1, 3.1, 3.4]

1. `git fetch origin && git checkout -b manager-v1 origin/attack-run`
   - `git log --oneline -1` shows a commit at or after `f48acf4`;
     `git merge-base --is-ancestor f48acf4 HEAD && echo ok` prints `ok`.
2. Read `docs/HANDOVER.md` §0 (11 hard rules).
3. `./build.sh`
   - ends without error; `ls upstream/third_party/gfootball_engine/libgame.*` lists the library.
4. Pin the build (outside git; `ops/local/` is ignored):
   `mkdir -p ops/local/lib_mv1 ops/local/engine_mv1/gfootball_engine`
5. `cp upstream/third_party/gfootball_engine/libgame.* ops/local/lib_mv1/`
6. `cd ops/local/engine_mv1/gfootball_engine && ln -sfn $(git rev-parse --show-toplevel)/upstream/third_party/gfootball_engine/__init__.py __init__.py && ln -sfn $(git rev-parse --show-toplevel)/upstream/third_party/gfootball_engine/data data && ln -sfn $(git rev-parse --show-toplevel)/upstream/third_party/fonts fonts && ln -sfn ../../lib_mv1/libgame.* . && ln -sfn libgame.* _gameplayfootball.so && cd -`
   - `ls -l ops/local/engine_mv1/gfootball_engine` shows 5 links, none red/broken.
7. `PYTHONPATH=ops/local/engine_mv1:upstream:. $PY -c "import gfootball, gfootball_engine; print(gfootball.__file__, gfootball_engine.__file__)"`
   - first path inside `upstream/gfootball/`, second inside `ops/local/engine_mv1/`. [3.4]
8. `PYTHONPATH=ops/local/engine_mv1:upstream:. nice -n 19 $PY -m manager.style_switch_check`
   - 2 `KICK-OFF ... PASS identical`, 12 `SWITCH ... PASS identical`,
     `CONTROL ... PASS (differs, ...)`, last line `ALL PASS`. Takes a few minutes (an estimate).
   - KICK-OFF compares with `runs/style_habit_screen/npz/...`: those traces are NOT in git. If the
     file is missing it crashes with `FileNotFoundError`: then run only the SWITCH and CONTROL parts
     (`$PY -c "import manager.style_switch_check as c; print(c.switch(), c.control())"` with the same
     PYTHONPATH and nice) and expect `True True`.
9. Paste the output into `docs/manager_v1/REPORT.md` §2 and commit:
   `git add docs/manager_v1/REPORT.md && git commit -m "Manager v1: switch check on my machine"`

**Phase 1 pass:** step 8 ends `ALL PASS` (or `True True` for the SWITCH/CONTROL fallback).
**Fail:** any SWITCH differs, or CONTROL says identical → stop, push, tell Tejas. Do not work around it.

## Phase 2: the environment [2.1, 3.2, 3.3, 3.6]

10. Write `manager/v1/__init__.py` (empty) and `manager/v1/env.py` with `ManagerEnv` exactly as in brief §2.1.
11. Smoke: one match with `always_gegen` (choice 1 every decision), seed 15001, `theirs="dribbler"`, `gap="equal"`.
    - 10-60 decisions, every `info["dt"]` between 50 and 300 (the last may be shorter), every `info["trigger"]` from brief §2.1, and over the match each trigger type except goals fires at least once; `done` after step 3000; final `info["score"]` is a pair of ints; no exception from the difficulty assert.
12. Leak check: `grep -n "theirs\|gap\|difficulty\|seed" manager/v1/env.py`
    - every hit is in setup code, none inside the function that builds `obs`. [3.3]
13. Measure speed: 6 matches in 6 processes (`spawn` pool), write the seconds per match in your report.
14. Difficulty sanity: 6 matches each of `always_gegen` at `weaker`, `equal`, `stronger` (seeds 15801-15806, habit `dribbler`).
    - mean goal difference orders stronger > equal > weaker (Tejas: +1.64, +1.01, +0.14 over 72 matches each). [3.2]
15. Commit `manager/v1/` with message `Manager v1: ManagerEnv`; push `manager-v1`.

## Phase 3: train [2.2, 3.5, 3.7, 3.8]

16. Write `manager/v1/train.py` (brief §2.2): one env per process, ≤ 6 processes, `nice -n 19`,
    seeds 15001-15799, habit × gap rotated evenly, checkpoint + resume, log per update.
17. Smoke: 2 updates.
    - checkpoint written under `runs/manager_v1/<run>/`; log shows mean points, style shares, switches per match, decisions per match by trigger, entropy.
18. Resume test: stop after update 2, start again.
    - continues from update 3, not 1.
19. Full run (length your call; 1000 matches ≈ 2.6 h on 6 processes, an estimate from Tejas's machine).
    - style shares not > 95% one style for 20 updates in a row; if they are, note it in the report. [3.7]
20. Write `manager/v1/eval.py` (brief §2.3); run it on 15800-15899 for every checkpoint you consider.
    - choose the checkpoint on 15800-15899 only. [3.8]
21. Train the control: same settings, observation shuffled across matches. Evaluate it the same way.

## Phase 4: counted test [4]

22. Write `runs/manager_v1/PREREGISTERED.md` with P1-P3 and the control from brief §4 and the date
    (values as Tejas agrees them).
23. `shasum -a 256 runs/manager_v1/PREREGISTERED.md > runs/manager_v1/frozen.sha256`
24. `git add -f runs/manager_v1/PREREGISTERED.md runs/manager_v1/frozen.sha256 && git commit -m "Manager v1: pass marks frozen" && git push`
25. Run `eval.py` on 15900-15999 (5 habits × 3 gaps rotated), all arms + the shuffled control.
26. `shasum -a 256 -c runs/manager_v1/frozen.sha256`
    - `OK`.
27. Write the report (brief §5), commit code + `summary.md` + report, push `manager-v1`, tell Tejas.

## What each phase produces

- Phase 1: the switch-check output on your machine; engine pin `ops/local/engine_mv1`.
- Phase 2: `ManagerEnv`; measured seconds per match; the difficulty ordering.
- Phase 3: a checkpoint chosen on 15800-15899; training curves; the shuffled-observation control.
- Phase 4: verdicts P1-P3 + control on 15900-15999.

## Pass and fail

- P0: `ALL PASS` (step 8).
- P1: points manager − always_gegen > 2 SE; P2: manager − random_choice > 2 SE; P3: goals against
  manager − always_gegen not > +2 SE; control (shuffled) must not pass P1. Proposals: Tejas's call.

## Where the plan stops itself

- Step 8 fails → stop (styles leak across switches; everything after would be built on it).
- Step 14 ordering wrong → stop (difficulty not applied).
- Step 19: if the policy is ≥ 95% one style on 15800-15899 for every checkpoint, skip phase 4's
  training-dependent arms; report "collapses to <style>" with the evaluation of the always-* arms.

## What could eat the time (seen before)

- Builds picking the wrong Python (CMake found a framework Python instead of the env's; `build.sh`
  sets the flags for this).
- A night run crashed on old `matches.jsonl` rows without a new key (`KeyError`).
- A run stalled with no error: watch that `matches.jsonl` keeps growing.
- Whole matches are slow (~56 s of one core each on Tejas's machine).

## Deliberately not in it

- Per-player add-ons (double-team, marking the runner, second balls): v2.
- The crosser habit (no signature yet).
- Moment policies (Rolando, Rodrigo): separate branches.
- The final manager test (seeds 9001-9256).
