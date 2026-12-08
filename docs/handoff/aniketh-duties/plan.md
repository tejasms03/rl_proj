# Plan: overlapping full-back, position-offset test (Aniketh)


Brackets point to the brief section, e.g. [3.9] = `brief.md` section 3.9. Run every command from
the repo root. `PY` = your conda env's python (3.10). `SHIM` = your pinned engine folder.

## Phase 1: engine builds and runs on your machine (BLOCKER) [2, 3.9, 3.10]

1. Plug the laptop in and keep the lid open. [3.15]
2. `git fetch origin && git switch -c duty-overlap origin/attack-run`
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
11. `R=$PWD; mkdir -p /tmp/smoke && cd /tmp/smoke && PYTHONPATH=$R/ops/local/engine_ref:$R/upstream:$R nice -n 19 $PY -m manager.situation_press press --seeds 7300-7300 --jobs 1; cd $R`
    - see: `seed 7300: N situations` and a table. Proves the replay tool runs here. It is run from `/tmp/smoke` on purpose: the tool writes to `runs/situations/<name>/` under the current folder, and the repo's `runs/situations/press/` holds a committed result that this would append to.

**Pass for phase 1:** steps 9-11 work. If step 6 fails, stop and send Tejas the last 30 lines of the build output.

## Phase 2: overlapping full-back (branch `duty-overlap`) [2.A, 3.4, 3.5, 3.6, 3.8, 3.11]

12. Add `SetOverlap(int full_back, int winger)` (full_back = -1 clears all) and its state to `TeamAIController` (`src/onthepitch/teamAIcontroller.hpp/.cpp`).
13. Add the movement: when that winger has the ball in the opponent's half (actual possession: `team->GetDesignatedTeamPossessionPlayer()`), the full-back's target is beyond the ball on the outside, near the touchline, at sprint; stay level with their last defender until the ball is played forward (offside, see brief 1). Copy the `set_counter` override at the end of `default_def.cpp`, `default_mid.cpp`, `default_off.cpp` (search `counter run`).
14. Add `set_overlap_python` + `.def("set_overlap", ...)` in `ai.cpp`, `FootballEnvCore.set_overlap(left_team, full_back, winger)`, `FootballEnv.set_overlap(side, full_back, winger)` (copy `set_counter`).
15. `bash ops/build_engine.sh`, then pin: `mkdir -p ops/local/lib_overlap && cp upstream/third_party/gfootball_engine/libgame.* ops/local/lib_overlap/`; shim `ops/local/engine_overlap` (as step 8).
16. `PYTHONPATH=ops/local/engine_overlap:upstream:. nice -n 19 $PY -m manager.marking_check --inert-trace ops/local/overlap.npz` then `PYTHONPATH=ops/local/engine_overlap:upstream:. $PY -m manager.marking_check --compare ops/local/ref.npz ops/local/overlap.npz`
    - see: `INERT: identical`. If not: your change runs when the lever is off; fix before going on. [3.10]
17. Smoke script (scratch, not committed): one seed, one "winger receives in their half" snapshot, replay none vs `set_overlap("left", 3, 10)`; print the left-back's and the ball's x every 5 steps.
    - see: with the lever the left-back passes the ball's x within 3 s; without it he does not. If not, check [3.4] and [3.5].
18. Write `manager/situation_overlap.py` (trigger: winger slot 10 or 1 receives in their half; arms none / overlap with LB 3 + LM 10 and RB 6 + RM 1; measures: full-back ahead of the ball within 3 s, passes to him, crosses, our xG in 10 s, free kicks; `_clear` adds `set_overlap("left", -1, -1)`) [2.A, 3.6, 3.7, 3.11].
19. Run it from `/tmp/smoke` (as step 11) on 2 seeds; print 5 triggered situations and check by eye each is "winger just received, their half, open play".
20. Write `runs/situations/overlap/PREREGISTERED.md` (date, why, setup, seeds 7301-7340, primary, pass mark, control, decision). [4]
21. `shasum -a 256 runs/situations/overlap/PREREGISTERED.md manager/situation_overlap.py manager/situation_replay.py > runs/situations/overlap/frozen.sha256`
22. `git add` the C++/Python changes and `git add -f runs/situations/overlap/PREREGISTERED.md runs/situations/overlap/frozen.sha256`; commit (no attribution lines); `git push -u origin duty-overlap`.
23. `PYTHONPATH=ops/local/engine_overlap:upstream:. nice -n 19 $PY -m manager.situation_overlap overlap --seeds 7301-7340 --jobs 4 > ops/local/overlap.log 2>&1`
    - see: `seed 73xx: N situations` lines, then the table; `runs/situations/overlap/summary.md`.
24. `shasum -a 256 -c runs/situations/overlap/frozen.sha256`
    - see: all `OK`.
25. Judge against your PREREGISTERED.md, not the printed header [3.3]; check free kicks per arm [3.8]; correct `summary.md` by hand if the header disagrees.
26. Whole matches: `manager/overlap_check.py` from `manager/press_noslide_check.py` (arms off / overlap, seeds 7401-7528, `_apply_upstream` kept) [3.1, 3.2]; PREREGISTERED.md + frozen.sha256 + commit first; then `PYTHONPATH=ops/local/engine_overlap:upstream:. nice -n 19 $PY -m manager.overlap_check --jobs 4`.
    - see: `runs/overlap/summary.md`; count seeds where overlap differs from off on xG: must be most of 128 [3.1].
27. `git add -f` both run folders' `summary.md` and jsonl; commit; push; report to Tejas [5].

## Phase 3: position-offset test (branch `lever-offset` from `origin/attack-run`) [2.B]

28. `git switch -c lever-offset origin/attack-run`
29. Write `manager/situation_offset.py`: trigger = settled possession in their half (team 0 holds 2 s, ball x > 0); arms none / home `attack=(0, 0)` / attacking `attack=(15, 0)` / inverted `attack=(5, -10)` on slot 3, and deep striker `attack=(-15, 0)` on slot 2; `_clear` adds `set_position_offset("left", -1)`; measure = mean position over 10 s minus the none arm's, and distance to the ordered spot.
30. Write `runs/situations/offset/PREREGISTERED.md` (seeds 7601-7640, the stays-home control [4]); `shasum -a 256 runs/situations/offset/PREREGISTERED.md manager/situation_offset.py manager/situation_replay.py > runs/situations/offset/frozen.sha256`; commit; push.
31. `PYTHONPATH=ops/local/engine_ref:upstream:. nice -n 19 $PY -m manager.situation_offset offset --seeds 7601-7640 --jobs 4`
    - see: `runs/situations/offset/summary.md`; the stays-home row shows no move (within 2 SE).
32. If a profile does not reach within 3 m: trace one situation (positions + `get_last_commands("left")` every 5 steps), find the rule (start with `ApplyOffsideTrap` and `GetLazyVelocity` in `default_def.cpp`, `default_mid.cpp`, `default_off.cpp`), bypass it for players with an offset, rebuild, pin, inert check, re-test as v2 on seeds 7641-7680.
33. Commit, push, report.

## Phase 4: sweeper keeper (branch `duty-sweeper`, job 3)

34. Do this after phases 2 and 3: follow `plan_sweeper.md` from its step 1, with `brief_sweeper.md` as its brief. It reuses your phase 1 build and `ops/local/ref.npz`. Seeds 8101-8999 (moved from Bernard, who has no time).

## What each phase produces

- Phase 1: a working build, `ops/local/ref.npz` (your inert reference).
- Phase 2: `set_overlap`; `runs/situations/overlap/summary.md`; `runs/overlap/summary.md`.
- Phase 3: `runs/situations/offset/summary.md` (and v2 if fixed).
- Phase 4: `set_sweeper`; `runs/situations/sweeper/summary.md`; `runs/sweeper/summary.md`.

## Pass and fail

As frozen in each PREREGISTERED.md; proposals in brief section 4. The inert check (step 16) must say
`INERT: identical` before any counted run; otherwise nothing after it counts.

## Where the plan stops itself

- Phase 1 fails (no build): stop, send Tejas the build error. Nothing else can run.
- Step 17 shows no movement with the lever: do not run step 23; fix first.
- Overlap situation check FAILs on the control (full-back not ahead of the ball within 3 s): the duty
  never ran; skip the whole-match step until it does.
- Offset stays-home control moves: the measure is broken; fix the measure before judging profiles.

## What could eat the time (all seen on Tejas's machine)

- The build (Boost Python / SDL paths) on a new machine: unmeasured on yours.
- Laptop sleep: a closed lid on battery paused a run for 3 hours.
- An estimate from Tejas's machine (not yours): 40-seed situation replay about 15-20 min at 4 jobs;
  512 whole matches about 45-50 min at 4 jobs while awake.
- A bug found after a run means a full re-run (the stacking bug cost one 512-match run).

## Deliberately not in it

- No changes to existing levers (press, marking, step out, counter runs): Tejas's machine owns those.
- No style re-test or "how to beat each style" table: needs every branch merged (Tejas).
- No training of networks.
- No edits to `docs/DECISIONS.md` or other roles' folders.
