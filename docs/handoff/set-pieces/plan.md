# Plan: set pieces (free-kick kicker, then team policy)

Section numbers in [ ] point to `brief.md`. Run every command from the root of your clone, exactly as
written. After each step compare with "see:". **Any difference: STOP** and write the STOP report [5.2].
Python is `~/miniconda3/envs/grf/bin/python` everywhere; if step 4 fails because your conda is elsewhere,
STOP and ask Tejas (don't edit the commands).

Who runs what: both of you do phase 1 on your own machine. Phases 2 and 3 can run at the same time, one
each [0]. Phases 4-5 run on the machine that did phase 2 (they need the fixed engine). Write the split
in `docs/set_pieces/REPORT.md` section 0 before step 12 [5.1].

## Phase 1: setup (each machine)

1. Laptop plugged in, lid open, nothing else running GRF.
   - see: `pgrep -fl gfootball` prints nothing
2. `cd ~/projects/rl_proj && git fetch origin && git checkout set-pieces && git pull --ff-only` (the
   folder is the only thing you may change, if your clone is elsewhere) [READ THIS FIRST, 1]
   - see: `Already up to date.` or a fast-forward; no conflict
3. `git status --short && git log --oneline -1`
   - see: no file lines; the last commit is the one that added this `plan.md` or a later one
4. `~/miniconda3/envs/grf/bin/python --version`
   - see: `Python 3.10.x`
5. `./build.sh` [3.3]
   - see: the last line is `Installed into .../envs/grf (Python 3.10)`
6. `mkdir -p runs/local/engine_sp && cp -R "$(~/miniconda3/envs/grf/bin/python -c 'import gfootball_engine, os; print(os.path.dirname(gfootball_engine.__file__))')" runs/local/engine_sp/` [3.3, 3.4]
   - see: `ls runs/local/engine_sp/gfootball_engine/__init__.py` lists the file
7. `git check-ignore runs/local/engine_sp/gfootball_engine/__init__.py` [3.4]
   - see: it prints that path (the pin is ignored by git)
8. `git status --short`
   - see: nothing
9. `PYTHONPATH=runs/local/engine_sp:upstream:. ~/miniconda3/envs/grf/bin/python -c "import gfootball; print(gfootball.__file__)"` [3.3]
   - see: `<your clone>/upstream/gfootball/__init__.py`
10. `PYTHONPATH=runs/local/engine_sp:upstream:. ~/miniconda3/envs/grf/bin/python -c "import gfootball_engine; print(gfootball_engine.__file__)"` [3.3]
    - see: `<your clone>/runs/local/engine_sp/gfootball_engine/__init__.py`
11. `PYTHONPATH=runs/local/engine_sp:upstream:. nice -n 19 ~/miniconda3/envs/grf/bin/python -m manager.marking_check --inert-trace runs/local/inert_before.npz` [3.2]
    - see: `{'seed1': (1500, 49), 'seed2': (1500, 49)}` (other log lines above it are fine)

## Phase 2: the blocker (BLOCKER: phases 4-5 can't start until step 22 passes) [2.1]

12. `grep -n "_SetPieceCommand" upstream/third_party/gfootball_engine/src/onthepitch/player/controller/playercontroller.cpp upstream/third_party/gfootball_engine/src/onthepitch/player/controller/humancontroller.cpp && grep -n "GetPieceTaker\|TouchPending" upstream/third_party/gfootball_engine/src/onthepitch/referee.cpp`
    - see: hits in all three files, near the lines in brief §2.1 (337; ~302; 299 and 257)
13. `PYTHONPATH=runs/local/engine_sp:upstream:. nice -n 19 ~/miniconda3/envs/grf/bin/python ops/diag/set_piece_control_check.py 16219 626` [3.1]
    - see: six lines, each ending `restart at step 5, ball 8 steps later at [  8.8 -13.5]`
    - **if the AI line (the first) differs: platform difference, STOP** [4 PM0]
14. Add temporary `fprintf(stderr, ...)` lines in the three files to find which code takes the kick
    (which controller, which player, which command) [2.1 "What is not known"]
    - see: the files compile in step 15
15. `./build.sh`
    - see: `Installed into .../envs/grf (Python 3.10)`
16. `PYTHONPATH=upstream:. nice -n 19 ~/miniconda3/envs/grf/bin/python ops/diag/set_piece_control_check.py 16219 626 2>&1 | tail -80`
    (no pin on purpose: this runs the diagnostic build just installed)
    - see: your `fprintf` lines; write what took the kick (file:line) in your notes for REPORT §2
17. Write the fix in the three files only [2.1 "The fix must"], and delete every temporary `fprintf`
    - see: `git diff --stat` lists only `humancontroller.cpp`, `playercontroller.cpp`, `referee.cpp`;
      `git diff | grep fprintf` prints nothing
18. `./build.sh`
    - see: `Installed into .../envs/grf (Python 3.10)`
19. `rm -rf runs/local/engine_fix && mkdir -p runs/local/engine_fix && cp -R "$(~/miniconda3/envs/grf/bin/python -c 'import gfootball_engine, os; print(os.path.dirname(gfootball_engine.__file__))')" runs/local/engine_fix/`
    - see: `ls runs/local/engine_fix/gfootball_engine/__init__.py` lists the file
20. `PYTHONPATH=runs/local/engine_fix:upstream:. nice -n 19 ~/miniconda3/envs/grf/bin/python ops/diag/set_piece_control_check.py 16219 626` [3.1, 4 PM0]
    - see: first line still `restart at step 5, ball 8 steps later at [  8.8 -13.5]`; at least 4 of
      the other 5 lines end more than 1 m from `[8.8, -13.5]`, and at least 2 of those differ from each
      other by more than 1 m
21. `PYTHONPATH=runs/local/engine_fix:upstream:. nice -n 19 ~/miniconda3/envs/grf/bin/python -m manager.marking_check --inert-trace runs/local/inert_after.npz`
    - see: `{'seed1': (1500, 49), 'seed2': (1500, 49)}`
22. `PYTHONPATH=runs/local/engine_fix:upstream:. ~/miniconda3/envs/grf/bin/python -m manager.marking_check --compare runs/local/inert_before.npz runs/local/inert_after.npz` [3.2]
    - see: `INERT: identical`
23. If step 20 or 22 failed: one more attempt from step 17. If it fails again: STOP [2.1]
    - see: steps 20 and 22 pass within two attempts
24. `git add upstream/third_party/gfootball_engine/src/onthepitch/player/controller/humancontroller.cpp upstream/third_party/gfootball_engine/src/onthepitch/player/controller/playercontroller.cpp upstream/third_party/gfootball_engine/src/onthepitch/referee.cpp && git commit -m "Engine: a policy-controlled taker takes our free kick; inert for AI-only play" && git pull --ff-only && git push origin set-pieces` [3.12]
    - see: pushed; `git status --short` shows nothing

## Phase 3: pools and the evaluation script (no fix needed: built with the phase 1 pin) [2.2, 3.6]

25. `PYTHONPATH=runs/local/engine_sp:upstream:. nice -n 19 ~/miniconda3/envs/grf/bin/python -m manager.moment_pool set_piece --ours gegen2 --seeds $(seq 14800 14899) --jobs 6 --out runs/pools/set_piece_gegen2_train.pkl`
    - see: `runs/pools/set_piece_gegen2_train.pkl: N moments from 100 matches (...); by habit {...}`
      with **N ≥ 150, else STOP** [4 Pool size]. Copy the line into REPORT §3.
26. `PYTHONPATH=runs/local/engine_sp:upstream:. nice -n 19 ~/miniconda3/envs/grf/bin/python -m manager.moment_pool set_piece --ours gegen2 --seeds $(seq 14900 14919) --jobs 6 --out runs/pools/set_piece_gegen2_eval.pkl`
    - see: `... N moments from 20 matches ...`, N > 0
27. `PYTHONPATH=runs/local/engine_sp:upstream:. nice -n 19 ~/miniconda3/envs/grf/bin/python -m manager.moment_pool set_piece --ours gegen2 --seeds $(seq 14920 14989) --jobs 6 --out runs/pools/set_piece_gegen2_test.pkl` [3.7]
    - see: `... N moments from 70 matches ...` with **N ≥ 60, else STOP**. Never load this file again
      before step 38.
28. `PYTHONPATH=runs/local/engine_sp:upstream:. ~/miniconda3/envs/grf/bin/python -c "from outfield.env.moment import MomentEnv; e = MomentEnv(moment={'pool': 'runs/pools/set_piece_gegen2_eval.pkl', 'task': 'set_piece', 'n_slots': 1}); e.reset(seed=0); c = e._env.unwrapped._config; print('left', c['left_team_difficulty'], 'right', c['right_team_difficulty'])"` [3.9]
    - see: `left 0.95 right 0.95`
29. Write `manager/set_piece_eval.py` exactly to brief §2.2 (interface, arms, output lines, SE over
    match seeds, resumable); nothing else [READ THIS FIRST 4]
    - see: `git status --short` shows only `?? manager/set_piece_eval.py`
30. `PYTHONPATH=runs/local/engine_sp:upstream:. ~/miniconda3/envs/grf/bin/python -m manager.set_piece_eval --help`
    - see: options `--pool`, `--n-slots`, `--checkpoint`, `--defer-twice`, `--out`, and no others
31. `PYTHONPATH=runs/local/engine_sp:upstream:. nice -n 19 ~/miniconda3/envs/grf/bin/python -m manager.set_piece_eval --pool runs/pools/set_piece_gegen2_eval.pkl --n-slots 1 --defer-twice --out runs/set_pieces/control_eval.jsonl` [3.5, 4 Control]
    - see: four lines `net: B-A +0.000 ± 0.000 (moments N, seeds M)` and the same for `xg_for`,
      `xg_against`, `lost`; N = the step 26 count. Any non-zero: STOP.
32. `~/miniconda3/envs/grf/bin/python -c "import json; r=[json.loads(l) for l in open('runs/set_pieces/control_eval.jsonl')]; k=[x[2:] for x in r[0] if x.startswith('a_') and x != 'a_outcome']; print(len(r), all(d['a_'+x]==d['b_'+x] for d in r for x in k))"`
    - see: `N True` (N as in step 31)
33. `git add manager/set_piece_eval.py && git commit -m "set_piece_eval: policy vs always-defer on every moment of a pool, SE over match seeds" && git pull --ff-only && git push origin set-pieces`
    - see: pushed; `git status --short` shows nothing

## Phase 4: the kicker (on the phase 2 machine; needs steps 22 and 33 passed) [4 PM1]

34. `git pull --ff-only`, then copy the three pools from the phase 3 machine into `runs/pools/` (if
    phase 3 ran elsewhere; any file transfer you like, never through git)
    - see: `ls runs/pools/set_piece_gegen2_*.pkl` lists train, eval, test
35. Write `docs/set_pieces/PREREGISTERED.md`: today's date, PM1 and PM2 copied word for word from brief
    §4, the pools' moment counts from steps 25-27, the commit hash of `manager/set_piece_eval.py`. Send
    it to Tejas and wait for his OK [4]
    - see: Tejas's OK in writing (paste it into the file)
36. `shasum -a 256 docs/set_pieces/PREREGISTERED.md manager/set_piece_eval.py mappo/presets.py > docs/set_pieces/frozen.sha256 && git add docs/set_pieces/PREREGISTERED.md docs/set_pieces/frozen.sha256 && git commit -m "Set pieces: pass marks frozen before the counted runs" && git pull --ff-only && git push origin set-pieces`
    - see: pushed
37. `PYTHONPATH=runs/local/engine_fix:upstream:. ~/miniconda3/envs/grf/bin/python -m mappo.run --preset SP_kicker --seed 1 --print-config | grep -n "n_slots\|set_piece_gegen2\|init_from"`
    - see: `"n_slots": 1`, the train and eval pool paths, `init_from` = `checkpoints/Midfielder_Policy/checkpoint.pt`
38. `PYTHONPATH=runs/local/engine_fix:upstream:. nice -n 19 ~/miniconda3/envs/grf/bin/python -m mappo.run --preset SP_kicker --seed 1`
    - see: a new folder `runs/SP_kicker/<YYYYMMDD_HHMMSS>_s1/` with `checkpoint.pt` and `actor.pt`
      after update 1000 (time not measured; the 2-update smoke ran 44-53 env steps/s on Tejas's Mac)
39. `shasum -a 256 -c docs/set_pieces/frozen.sha256` [3.7]
    - see: three `OK` lines
40. `PYTHONPATH=runs/local/engine_fix:upstream:. nice -n 19 ~/miniconda3/envs/grf/bin/python -m manager.set_piece_eval --pool runs/pools/set_piece_gegen2_test.pkl --n-slots 1 --checkpoint runs/SP_kicker/<the step 38 folder>/actor.pt --out runs/set_pieces/pm1_test.jsonl` (the counted test: once, never re-run) [3.7, 4 PM1]
    - see: four lines `<key>: B-A ... (moments N, seeds M)` with N = the step 27 count. Paste them
      into REPORT §4 with the PM1 verdict.

## Phase 5: the team (only if PM1 passed) [4 PM2]

41. `PYTHONPATH=runs/local/engine_fix:upstream:. ~/miniconda3/envs/grf/bin/python -m mappo.run --preset SP_team --seed 2 --set run.init_from=runs/SP_kicker/<the step 38 folder>/checkpoint.pt --print-config | grep -n "n_slots\|init_from"`
    - see: `"n_slots": 4` and `init_from` = that `checkpoint.pt`
42. `PYTHONPATH=runs/local/engine_fix:upstream:. nice -n 19 ~/miniconda3/envs/grf/bin/python -m mappo.run --preset SP_team --seed 2 --set run.init_from=runs/SP_kicker/<the step 38 folder>/checkpoint.pt`
    - see: `runs/SP_team/<YYYYMMDD_HHMMSS>_s2/` with `checkpoint.pt` and `actor.pt` after update 1000
43. `shasum -a 256 -c docs/set_pieces/frozen.sha256`
    - see: three `OK` lines
44. `PYTHONPATH=runs/local/engine_fix:upstream:. nice -n 19 ~/miniconda3/envs/grf/bin/python -m manager.set_piece_eval --pool runs/pools/set_piece_gegen2_test.pkl --n-slots 4 --checkpoint runs/SP_team/<the step 42 folder>/actor.pt --out runs/set_pieces/pm2_test.jsonl` (once)
    - see: four lines as in step 40; paste into REPORT §4 with the PM2 verdict

## Phase 6: report [5.1]

45. Finish `docs/set_pieces/REPORT.md` in the section order of brief §5.1 (every number with its file path)
    - see: sections 0-6 present
46. `git add docs/set_pieces/REPORT.md && git commit -m "Set pieces: result" && git pull --ff-only && git push origin set-pieces`
    - see: pushed; `git show --stat HEAD` lists only `REPORT.md`

## What each phase produces

- Phase 1: a pinned engine per machine (`runs/local/engine_sp`) and the before-trace for the inert check.
- Phase 2: an engine where our policy kicker's own kick takes the free kick, proven inert (PM0).
- Phase 3: three pools with their moment counts and `manager/set_piece_eval.py`, its control at exactly 0.
- Phase 4: the trained kicker and the PM1 verdict on the test pool.
- Phase 5: the team policy and the PM2 verdict.

## Pass and fail [4]

- PM0: step 20 (AI line unchanged; ≥ 4 of 5 policy lines > 1 m away, ≥ 2 differing > 1 m) and step 22 (`INERT: identical`).
- Pools: train ≥ 150 moments (step 25), test ≥ 60 (step 27).
- Control: step 31-32 exactly 0 / `True`.
- PM1: step 40, `net` B − A above 0 by more than 2 SE; `xg_against` not above 0 by more than 2 SE.
- PM2: step 44, `net` B − A above 0 by more than 2 SE.

## Where the plan stops itself

- Step 13, the AI line differs: platform difference, STOP.
- Step 23, two attempts fail: STOP with what step 16 showed.
- Step 25 < 150 or step 27 < 60 moments: STOP (more seeds is Tejas's decision).
- Steps 31-32 not exactly 0: STOP (levers dropped after `set_state`, brief §3.5).
- PM1 fails: skip phase 5, go to phase 6. That is a valid result.

## What could eat the time (seen on Tejas's Mac)

- The installed old engine imported without any error (2026-12-09): steps 9-10 catch it. On Tejas's Mac
  the installed engine is older than this branch and fails with `'GameEnv' object has no attribute
  'set_high_line'` if `./build.sh` is skipped.
- `ops/local/` is tracked on this branch: pins only under `runs/local/` (steps 6-8).
- zsh doesn't split a command held in a variable: type commands as written (the `$(seq ...)` in steps
  25-27 works in zsh and bash).
- Pool building: about 10 min per 100 matches on 6 cores (an estimate from about 860 matches/h on 8
  cores on Tejas's Mac); training time is not measured.

## Deliberately not in it

- Changing the trigger, the task window, the reward or the presets.
- Any second training seed, extra evaluation, or tuning after the test pool is used.
- Their-half-only free kicks, corners, throw-ins (Tejas's call after the report).
- Editing `docs/DECISIONS.md` or `docs/policies/REPORT.md`.
