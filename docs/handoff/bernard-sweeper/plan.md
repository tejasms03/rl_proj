# Plan: sweeper keeper for the engine's own keepers (Bernard)

Brackets point to the brief section, e.g. [3.1] = `brief.md` section 3.1. Run every command from
the repo root. `PY` = your conda env's python (3.10). `SHIM` = your pinned engine folder.

## Phase 1: engine builds and runs on your machine (BLOCKER) [2, 3.8]

1. Plug the laptop in and keep the lid open. [3.10]
2. `git fetch origin && git switch -c duty-sweeper origin/attack-run`
   - see: `git log --oneline -1` shows the latest `attack-run` commit.
3. `$PY -V`
   - see: `Python 3.10.x` (the build uses `-DBoost_PYTHON_VERSION=3.10`).
4. Open `ops/build_engine.sh`; set `P=` to your conda env folder and `E=` to `<repo>/upstream/third_party/gfootball_engine`.
5. On Linux only: change the last line to `ln -sf libgame.so _gameplayfootball.so`. (Unverified on Linux: check step 6's output.)
6. `bash ops/build_engine.sh`
   - see: ends without `error`; `ls upstream/third_party/gfootball_engine/libgame.*` lists the library.
7. `mkdir -p ops/local/lib_ref && cp upstream/third_party/gfootball_engine/libgame.* ops/local/lib_ref/`
8. Make `ops/local/engine_ref/gfootball_engine/` with links: `__init__.py`, `data` (both from `upstream/third_party/gfootball_engine/`), `fonts` (`upstream/third_party/fonts`), `libgame.<ext>` -> `ops/local/lib_ref/libgame.<ext>`, `_gameplayfootball.so` -> `libgame.<ext>` (absolute paths). [docs/HANDOVER.md "Engine shims"]
9. `PYTHONPATH=ops/local/engine_ref:upstream:. $PY -c "import gfootball_engine; print(gfootball_engine.__file__)"`
   - see: a path inside `ops/local/engine_ref`.
10. `PYTHONPATH=ops/local/engine_ref:upstream:. nice -n 19 $PY -m manager.marking_check --inert-trace ops/local/ref.npz`
    - see: `ops/local/ref.npz` exists (your inert reference).
11. `git show origin/ppo:manager/sweep.py > /tmp/sweep_reference.py` (read only; not committed on this branch)
    - see: the file has `def sweep_target(raw)` and the constants `SPRINT`, `START_S`, `MARGIN_S`, `MAX_OUT_M`, `HIGH_M`.

**Pass for phase 1:** steps 9-10 work. If step 6 fails, stop and send Tejas the last 30 lines of the build output.

## Phase 2: build the lever [2, 3.2, 3.3]

12. Add `SetSweeper(bool on, float margin_s)` and state `sweeperOn = false`, `sweeperMargin = 0.3f` to `TeamAIController` (`src/onthepitch/teamAIcontroller.hpp/.cpp`).
13. In `TeamAIController::Process` (near `// trigger attacking runs`, about line 224): every step, if `sweeperOn` and the rule holds (port of `sweep_target`, in engine metres), call `ApplyKeeperRush()`; keep calling while it holds (it lasts 300 ms). [3.2, 3.3]
14. Add `set_sweeper_python` + `.def("set_sweeper", ...)` in `ai.cpp`, `FootballEnvCore.set_sweeper(left_team, on, margin_s=0.3)`, `FootballEnv.set_sweeper(side, on, margin_s=0.3)` (copy `set_step_out`).
15. `bash ops/build_engine.sh`; pin to `ops/local/lib_sweeper`; shim `ops/local/engine_sweeper` (as step 8).
16. `PYTHONPATH=ops/local/engine_sweeper:upstream:. nice -n 19 $PY -m manager.marking_check --inert-trace ops/local/sweeper.npz` then `... --compare ops/local/ref.npz ops/local/sweeper.npz`
    - see: `INERT: identical`. [3.8]
17. Smoke script (scratch): `manager.situation_replay._env(8101)` (all players game AI) [3.1]; play until their ball is loose behind our deepest outfield player; snapshot; replay none vs `set_sweeper("left", True, 0.3)`; print keeper position, ball position, and your C++ debug count of `ApplyKeeperRush` calls every 0.1 s.
    - see: with the lever, rush calls > 0 and the keeper moves toward the ball until he reaches it or the rule stops; the predicted interception point and the ball's later position agree within about 2 m [3.3]. Without it, no rush calls.

## Phase 3: situation replay [2, 3.6, 3.7]

18. Write `manager/situation_sweeper.py` (trigger, arms none/sweeper, measures, `_clear` extended with `set_sweeper("left", False)`).
19. Run it on 2 seeds into a scratch name; print 5 triggered situations; check by eye each is "their ball in behind our line, within 35 m of our goal".
20. Write `runs/situations/sweeper/PREREGISTERED.md` (date, why, setup, seeds 8101-8140, primary, pass mark, control, decision). [4]
21. `shasum -a 256 runs/situations/sweeper/PREREGISTERED.md manager/situation_sweeper.py manager/situation_replay.py > runs/situations/sweeper/frozen.sha256`
22. Commit the C++/Python changes and `git add -f` the two run files (no attribution lines); `git push -u origin duty-sweeper`.
23. `PYTHONPATH=ops/local/engine_sweeper:upstream:. nice -n 19 $PY -m manager.situation_sweeper sweeper --seeds 8101-8140 --jobs 4 > ops/local/sweeper.log 2>&1`
    - see: `runs/situations/sweeper/summary.md`.
24. `shasum -a 256 -c runs/situations/sweeper/frozen.sha256`
    - see: all `OK`.
25. Judge by PREREGISTERED.md, not the printed header [3.7]; correct `summary.md` by hand if they disagree.

## Phase 4: whole matches with the engine keeper [2, 3.1, 3.4, 3.5, 3.9]

26. Write `manager/sweeper_check.py` from `manager/press_noslide_check.py`, but play full matches in the all-AI environment (`manager.situation_replay._env(seed)`, `_base(u)`, step to the end), arms off / sweeper, seeds 8201-8328, every arm played; record goals, shots against, shots from more than 25 m, freezes (ball moving < 3 m over 300 open-play steps). Wrap anything per process, not per match. [3.4]
27. PREREGISTERED.md + frozen.sha256 + commit + push first.
28. `PYTHONPATH=ops/local/engine_sweeper:upstream:. nice -n 19 $PY -m manager.sweeper_check --jobs 4`
    - see: `runs/sweeper/summary.md`; count seeds where sweeper differs from off: most of 128. [3.5]
29. `git add -f` the run folders' `summary.md` and jsonl; commit; push; report to Tejas. [5]

## What each phase produces

- Phase 1: a working build and `ops/local/ref.npz`.
- Phase 2: `set_sweeper`, inert-checked.
- Phase 3: `runs/situations/sweeper/summary.md`.
- Phase 4: `runs/sweeper/summary.md`.

## Pass and fail

As frozen in each PREREGISTERED.md; proposals in brief section 4. `INERT: identical` at step 16 before
any counted run.

## Where the plan stops itself

- Phase 1 fails: stop; send Tejas the build error.
- Step 17 shows no rush calls with the lever: do not run phase 3; fix first.
- Situation control fails (keeper not first to the ball more often): the lever never fired; skip phase 4.

## What could eat the time

- The build on a new machine: unmeasured on yours.
- Laptop sleep (a closed lid on battery paused one of Tejas's runs for 3 hours).
- An estimate from Tejas's machine (not yours): 40-seed situation replay about 15-20 min at 4 jobs;
  256 whole matches about 25 min at 4 jobs while awake.
- Testing on `AIManagerEnv` by mistake: "no effect" with no error [3.1].

## Deliberately not in it

- No change to keeper v3 or the Python sweep rule on `ppo`.
- No 1 v 1 rush (sweep.py's `rush_target`): only the ball-in-behind sweep. Ask Tejas if you want it next.
- No style tests (Tejas's machine, after the merge).
- No edits to `docs/DECISIONS.md` or other roles' folders.
