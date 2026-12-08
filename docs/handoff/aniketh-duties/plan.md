# Plan: counter runs, overlapping full-back, position-offset test (Aniketh)

> **Update 2026-12-08 11:40: counter runs (section A, plan phase 2) were built on Tejas's machine**
> (`set_counter(side, player, window_s)` on `attack-run`, inert check passed; situation check running
> there, `runs/situations/counter`). **Skip them.** Your jobs: (B) overlapping full-back and (C) the
> position-offset test. Counter runs stay on Tejas's machine.


Brackets point to the brief section, e.g. [3.9] = `brief.md` section 3.9. Run every command from
the repo root. `PY` = your conda env's python (3.10). `SHIM` = your pinned engine folder.

## Phase 1: engine builds and runs on your machine (BLOCKER) [2, 3.9, 3.10]

1. Plug the laptop in and keep the lid open. [3.15]
2. `git fetch origin && git switch -c duty-counter origin/attack-run`
   - see: `git log --oneline -1` shows the latest `attack-run` commit.
3. `$PY -V`
   - see: `Python 3.10.x`. If not 3.10, stop: the engine's Boost Python build expects 3.10 (`ops/build_engine.sh` uses `-DBoost_PYTHON_VERSION=3.10`).
4. Open `ops/build_engine.sh`; set `P=` to your conda env folder and `E=` to `<repo>/upstream/third_party/gfootball_engine`.
5. On Linux only: in the same file, change the last line `ln -sf libgame.dylib _gameplayfootball.so` to `ln -sf libgame.so _gameplayfootball.so`. (Unverified on Linux: check what step 6 produces.)
6. `bash ops/build_engine.sh`
   - see: it ends without `error`; `ls upstream/third_party/gfootball_engine/libgame.*` lists the library.
7. `mkdir -p ops/local/lib_ref && cp upstream/third_party/gfootball_engine/libgame.* ops/local/lib_ref/`
8. Make the shim folder `ops/local/engine_ref/gfootball_engine/` containing links: `__init__.py` -> `upstream/third_party/gfootball_engine/__init__.py`, `data` -> `.../gfootball_engine/data`, `fonts` -> `upstream/third_party/fonts`, `libgame.<ext>` -> `ops/local/lib_ref/libgame.<ext>`, `_gameplayfootball.so` -> `libgame.<ext>` (absolute paths for the first four). [docs/HANDOVER.md "Engine shims"]
9. `PYTHONPATH=ops/local/engine_ref:upstream:. $PY -c "import gfootball_engine; print(gfootball_engine.__file__)"`
   - see: a path inside `ops/local/engine_ref`.
10. `PYTHONPATH=ops/local/engine_ref:upstream:. nice -n 19 $PY -m manager.marking_check --inert-trace ops/local/ref.npz`
    - see: finishes; `ops/local/ref.npz` exists. This is your inert reference (attack-run, no change of yours).
11. `R=$PWD; mkdir -p /tmp/smoke && cd /tmp/smoke && PYTHONPATH=$R/ops/local/engine_ref:$R/upstream:$R nice -n 19 $PY -m manager.situation_press press --seeds 7000-7000 --jobs 1; cd $R`
    - see: `seed 7000: N situations` and a table. Proves the replay tool runs here. It is run from `/tmp/smoke` on purpose: the tool writes to `runs/situations/<name>/` under the current folder, and the repo's `runs/situations/press/` holds a committed result that this would append to.

**Pass for phase 1:** steps 9-11 work. If step 6 fails, stop and send Tejas the last 30 lines of the build output.

## Phase 2: counter runs [2.A, 3.4, 3.5, 3.8, 3.11]

12. Add `SetCounter(int player, float window_s)`, state `std::map<Player*, float> counterWindow`, and the won-the-ball time to `TeamAIController` (`src/onthepitch/teamAIcontroller.hpp/.cpp`); detect winning the ball from `team->HasPossession()` (not `GetBestPossessionTeam()`), open play only.
13. Give each listed player in the window a run target in behind their last defender, away from the carrier, at sprint (see how `GetAttackingRunPlayer()` is used in `default_mid.cpp` about line 53).
14. Add `set_counter_python` + `.def("set_counter", ...)` in `ai.cpp`, `FootballEnvCore.set_counter`, `FootballEnv.set_counter` (copy `set_step_out`).
15. `bash ops/build_engine.sh`, then pin: `mkdir -p ops/local/lib_counter && cp .../libgame.* ops/local/lib_counter/`, shim `ops/local/engine_counter` (as step 8).
16. `PYTHONPATH=ops/local/engine_counter:upstream:. nice -n 19 $PY -m manager.marking_check --inert-trace ops/local/counter.npz` then `... --compare ops/local/ref.npz ops/local/counter.npz`
    - see: `INERT: identical`. If not: your change runs when the lever is off; fix before going on. [3.10]
17. Smoke script (scratch, not committed): one seed, one "we win the ball" snapshot, replay none vs `set_counter("left", s, 4.0)` for s in 1, 2, 10; print the three players' x every 5 steps.
    - see: with the lever they move toward their goal within 1 s and pass their last defender's x; without it they do not. If not, check [3.4] and [3.5].
18. Write `manager/situation_counter.py` (trigger, arms none/counter, measure, `_clear` extended) [2.A, 3.6, 3.7, 3.11].
19. Run it on 2 seeds into a scratch name; print 5 triggered situations and check by eye that each is "we just won it, our half, open play".
20. Write `runs/situations/counter/PREREGISTERED.md` (date, why, setup, seeds 7001-7040, primary measure, pass mark, control, decision). [4]
21. `shasum -a 256 runs/situations/counter/PREREGISTERED.md manager/situation_counter.py manager/situation_replay.py > runs/situations/counter/frozen.sha256`
22. `git add` the C++/Python changes and `git add -f runs/situations/counter/PREREGISTERED.md runs/situations/counter/frozen.sha256`; commit (no attribution lines); `git push -u origin duty-counter`.
23. `PYTHONPATH=ops/local/engine_counter:upstream:. nice -n 19 $PY -m manager.situation_counter counter --seeds 7001-7040 --jobs 4 > ops/local/counter.log 2>&1`
    - see: `seed 70xx: N situations` lines, then the table; `runs/situations/counter/summary.md`.
24. `shasum -a 256 -c runs/situations/counter/frozen.sha256`
    - see: all `OK`.
25. Judge against your PREREGISTERED.md, not the printed header [3.3]; also check free kicks per arm [3.8]. Correct `summary.md` by hand if the header disagrees.
26. Whole matches: `manager/counter_check.py` from `manager/press_noslide_check.py` (arms off / counter, seeds 7101-7228, `_apply_upstream` kept) [3.1, 3.2]; PREREGISTERED.md + frozen.sha256 + commit first; then `PYTHONPATH=ops/local/engine_counter:upstream:. nice -n 19 $PY -m manager.counter_check --jobs 4`.
    - see: `runs/counter/summary.md`; then count seeds where counter differs from off on xG: must be most of 128 [3.1].
27. `git add -f` both run folders' `summary.md` and jsonl; commit; push; report to Tejas [5].

## Phase 3: overlapping full-back (branch `duty-overlap` from `origin/attack-run`) [2.B]

28. `git switch -c duty-overlap origin/attack-run`
29. Repeat steps 12-27 for `SetOverlap(full_back, winger)` / `set_overlap(side, full_back, winger)`: library `ops/local/lib_overlap`, shim `ops/local/engine_overlap`, module `manager/situation_overlap.py`, situation seeds 7301-7340, whole-match script `manager/overlap_check.py` seeds 7401-7528, arms LB 3 with LM 10 and RB 6 with RM 1.

## Phase 4: position-offset test (branch `lever-offset` from `origin/attack-run`) [2.C]

30. `git switch -c lever-offset origin/attack-run`
31. Write `manager/situation_offset.py`: trigger = settled possession in their half (team 0 holds 2 s, ball x > 0); arms none / home `attack=(0, 0)` / attacking `attack=(15, 0)` / inverted `attack=(5, -10)` on slot 3, and deep striker `attack=(-15, 0)` on slot 2; `_clear` adds `set_position_offset("left", -1)`; measure = mean position over 10 s minus the none arm's, and distance to the ordered spot.
32. PREREGISTERED.md (seeds 7601-7640, the stays-home control [4]) + frozen.sha256 + commit + push.
33. `PYTHONPATH=ops/local/engine_ref:upstream:. nice -n 19 $PY -m manager.situation_offset offset --seeds 7601-7640 --jobs 4`
    - see: `runs/situations/offset/summary.md`; the stays-home row shows no move (within 2 SE).
34. If a profile does not reach within 3 m: trace one situation (positions + `get_last_commands("left")` every 5 steps), find the rule (start with `ApplyOffsideTrap` and `GetLazyVelocity` in `default_def.cpp`, `default_mid.cpp`, `default_off.cpp`), bypass it for players with an offset, rebuild, pin, inert check, re-test as v2 on seeds 7641-7680.
35. Commit, push, report.

## What each phase produces

- Phase 1: a working build, `ops/local/ref.npz` (your inert reference).
- Phase 2: `set_counter`; `runs/situations/counter/summary.md`; `runs/counter/summary.md`.
- Phase 3: `set_overlap`; `runs/situations/overlap/`, `runs/overlap/`.
- Phase 4: `runs/situations/offset/summary.md` (and v2 if fixed).

## Pass and fail

As frozen in each PREREGISTERED.md; proposals in brief section 4. The inert check (step 16) must say
`INERT: identical` before any counted run; otherwise nothing after it counts.

## Where the plan stops itself

- Phase 1 fails (no build): stop, send Tejas the build error. Nothing else can run.
- Step 17 shows no movement with the lever: do not run step 23; fix first.
- Counter situation check FAILs on the control (players not level with the last defender at 4 s):
  the duty never ran; skip the whole-match step until it does.
- Offset stays-home control moves: the measure is broken; fix the measure before judging profiles.

## What could eat the time (all seen on Tejas's machine)

- The build (Boost Python / SDL paths) on a new machine: unmeasured on yours.
- Laptop sleep: a closed lid on battery paused a run for 3 hours.
- An estimate from Tejas's machine (not yours): 40-seed situation replay about 15-20 min at 4 jobs;
  512 whole matches about 45-50 min at 4 jobs while awake.
- A bug found after a run means a full re-run (the stacking bug cost one 512-match run).

## Deliberately not in it

- No changes to existing levers (press, marking, step out): Tejas's machine owns those.
- No style re-test or "how to beat each style" table: needs every branch merged (Tejas).
- No training of networks.
- No edits to `docs/DECISIONS.md` or other roles' folders.
