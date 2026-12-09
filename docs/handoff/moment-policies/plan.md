# Plan: moment policies (Rolando, split with Rodrigo)

Section numbers in [brackets] point to `brief.md`. Pass marks are proposals until Tejas freezes them.

## Phase 0: setup (both)
1. `git fetch origin` [2.1]
   - see: `origin/attack-run`, `origin/mappo-of` listed by `git branch -r`
2. `git checkout -b moment-policies origin/attack-run` [2.1]
3. `git merge origin/mappo-of` [2.1]
   - see: conflicts in `outfield/env/env.py` and `outfield/env/actions.py` only
4. Resolve both files keeping both sides (attack-run: `ai_slots`, per-game reseed; mappo-of: drills, rewards) [2.1]
5. `./build.sh` [2.1]
   - see: the build finishes with no error
6. `PYTHONPATH=upstream:. python -m pytest tests/test_policy_contract.py tests/test_env_ai_slots.py -q` [2.1]
   - see: `3 passed, 1 xfailed` for the contract file; ai_slots tests pass
7. Run your usual `mappo` tests [2.1]
   - see: same results as on `mappo-of`
8. `git commit` the merge (no AI attribution lines), `git push -u origin moment-policies` [3.11]
9. Write the seed ranges in `docs/policies/REPORT.md`: Rolando 14001–14999, Rodrigo 13001–13999 [2.1]

## Phase 1: piece A, handover (Rolando; blocks B, C, D3+)
10. Add `OutfieldEnv.set_policy_slots(slots)` in `outfield/env/env.py` / `Adapter` in `outfield/env/actions.py` [2.2]
11. Inert check: one match with `set_policy_slots(())` every step vs one with no policy code, same seed [3.1]
    - see: identical traces
12. Reload one engine snapshot twice under `OutfieldEnv`, same actions, compare 100 steps of `obs["actor"]` [3.3]
    - see: identical
13. Handback check: hand a slot mid-kick and mid-run, hand it back, 1 s later the AI plays it [2.2, 3.7]
    - see: the shadow command resumes and the player moves
14. One whole match switching a slot every 2 s [2.2]
    - see: completes, no stall
15. Control: hand one slot to `FollowAI` for a whole match [4]
    - see: that player's distance covered falls clearly
16. Replace the `xfail` in `tests/test_policy_contract.py::test_mid_match_handover` with a real test of 11–14 [2.2]
    - see: `4 passed`
17. Write `manager/policy_runner.py` `run_match(policy, trigger, seed, ours_setup, theirs_setup, out_dir)` [2.2]
    - see: its trace loads in `manager.high_line_check.press_measures` and `manager.probe_report.side_metrics`
18. Push; tell Tejas and Rodrigo that A is done

## Phase 2: piece D1–D2, set-piece groundwork (Rodrigo; can start with phase 1)
19. Count our free kicks in their half and our xG within 10 s of each, from `runs/gegenpress_test/npz` and `runs/low_block_test/npz` (ask Tejas for the files; not in git) [2.5]
    - see: a per-match mean ± SE; write it in `REPORT.md`
20. Stop here if that xG is below 0.05 per match (proposal): report it and skip D3–D4 [where it cancels itself]
21. Add `SetPieceTaker` in `teamAIcontroller.cpp/.hpp`, used in `PrepareSetPiece`; `set_piece_taker(side, player)` in `football_env_core.py` and `football_env.py` [2.5]
22. Build; inert check vs the previous build [3.1]
    - see: `INERT: identical`
23. One match with a fixed taker [2.5]
    - see: the same slot takes every free kick

## Phase 3: piece B, hunters (Rolando, after phase 1)
24. Harvest "just lost it" snapshots: our side gegenpress (setters from `manager/gegenpress_test.py` `_run`), opponents on `short_passer`, `long_baller`, `dribbler`, `quick_counter`, training seeds only [2.3, 3.8]
25. Add a mappo preset for the hunter drill: start from a snapshot, 3 slots, ≤ 10 s, residual head, reward from [2.3]
26. Smoke: 2 updates [2.3]
    - see: rewards in range, no crash, overrule rate logged
27. Train; log won-back rate per 25 updates [2.3]
    - see: rises above the engine press rate on training snapshots
28. Write and freeze pass mark B (dated, sha256, committed) [4, 3.4]
29. Counted run with `manager/policy_runner.py`, fresh seeds, 40 per habit [4]
30. Write the verdict and diagnosis in `REPORT.md` [5]

## Phase 4: piece C, Aggressive_MF test (Rolando, after phase 1)
31. Harvest deep-regain snapshots, our side low block (setters from `manager/low_block_test.py` `_run`, `ours == "lowblock"`) [2.4]
32. Write and freeze pass mark C [4]
33. Replay each snapshot twice: AI carrier vs `Aggressive_MF` carrier ≤ 5 s, then the AI [2.4]
34. Measure final-third reach, ball lost, xG within 10 s; mean ± SE over matches [2.4, 3.4]
35. Verdict and diagnosis in `REPORT.md` [5]

## Phase 5: piece D3–D5, set-piece policies (Rodrigo, after phases 1 and 2)
36. Free-kick drill: spawn free kicks at random spots in their half, taker fixed, taker + 2 nearest controlled, warm start from `checkpoints/assist` [2.5]
37. Smoke, train, freeze pass mark D, counted run (40 seeds) [4]
38. Corners: the same with trigger `game_mode == 4` [2.5]
39. Penalty taker only if nearly free [2.5]
40. Verdicts in `REPORT.md`; push `moment-policies` [5]

## What each phase produces
- 0: a branch with the trainer and the contract together; tests green.
- 1: `set_policy_slots`, `policy_runner.run_match`, the contract test passing 4/4.
- 2: our xG from free kicks in their half per match (a number); a fixed-taker lever.
- 3: a hunter checkpoint and a verdict on won back within 10 s.
- 4: a verdict on whether `Aggressive_MF` carries in 11 v 11.
- 5: free-kick (and corner) checkpoints and verdicts.

## Pass / fail
As in brief §4 (proposals until frozen). A diagnosed fail is a valid result.

## Where the plan cancels itself
- Step 12 fails (snapshots don't replay under the wrapper): train B and D from whole matches instead,
  and tell Tejas before going on.
- Step 20: too little xG from free kicks → skip D3–D4.
- Phase 4 fails clearly → low block keeps the AI carrier; no training for C.
- Hunter training never beats the engine press on training snapshots (step 27) → stop before the
  counted run; report where the tackles fail.

## What could eat the time (seen before)
- The merge in step 4 (both files changed a lot on both sides).
- Free endings learned as the policy (Rolando's log: kick-out, stall, keeper catch).
- The ball head collapsing to "none" (Aggressive_MF): watch its entropy.
- `ss_difficulty` barely changing drills (Rolando's log): don't read rival strength from it.
- The wrong engine imported (run without the pinned path first).

## Deliberately not in it
- Whole-player training (D_box and the others stay Rolando's own plan).
- Offside trap and through-ball defending (parked for the human-UI work).
- Fixing the crosser and through-ball habits (Tejas is doing it on `attack-run`).
- Any change to the manager or the styles.
