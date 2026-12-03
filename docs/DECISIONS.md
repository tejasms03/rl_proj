# Decisions

Log of decisions for Touchline (RL football agents in Google Research Football, 11v11, with a manager that changes duties mid-match). Scope of this file: O2's work, the outfield rewards and drills.
One row per decision: a design choice, a threshold or setting, a pass mark set before a test, an experiment result, or something tried and dropped. Rows are never deleted; a later result that overturns an earlier one gets its own row.

| Date | Decision | Value | Evidence |
|---|---|---|---|
| 2026-12-02 | O2's focus is now rewards and drills | | Agreed between Ro (O2) and Rolando (O1) on 2026-12-02; the env wrapper is already on branch `env-wrapper` |
| 2026-12-02 | Linux build (WSL2 Ubuntu) needs the OpenGL dev packages from conda | `conda install -n grf -c conda-forge libgl-devel libopengl-devel libglx-devel libegl-devel` | Without them CMake stops at "Could NOT find OpenGL" although the system mesa dev packages were installed; with them `build.sh --clean` finished (Ro's machine, GNU 15.3.0) |
| 2026-12-02 | Result: engine tests pass on the Linux build | `tests/test_build.py` and `tests/test_action_set_v4.py`: all passed | pytest run on Ro's machine, branch `env-wrapper` |
| 2026-12-02 | Result: Linux build is deterministic but does not match the Mac reference files | `test_determinism` 21 passed; `test_equivalence` 14 failed, diverging at step 1 or 2 | pytest run on Ro's machine. Cause assumed, not verified: different compiler/platform from the Mac that recorded the references |
| 2026-12-02 | Result: 3 wrapper tests fail on Linux | 34 passed, 3 failed: `test_ranges`, `test_has_ball_agrees_everywhere`, `test_parallel_games` | pytest `tests/test_env_*.py`, branch `env-wrapper` (bdf367b). In the seed-3 random match our team never owned the ball (300 steps: nobody 207, them 93, us 0). `test_ranges` cause (a ball ~15 m high) is a guess, not verified |
| 2026-12-02 | Dropped: watching in the live game window on WSL | Use recorded MP4s instead | The window ran too slowly on Ro's machine (software rendering assumed) |
| 2026-12-02 | Dropped: fixed-rule demo policy (nearest player runs to the ball, others run forward) | Use the repo's scripted `TrianglePlay` | The rule gave the same attack every time and no goals |
| 2026-12-02 | Reward terms live in one module, each term returned separately | `outfield/env/rewards.py`: dict of `float32[11]` per term | `docs/training_plan.md` §2.3 asks for every term logged separately; team terms are equal for all present players, `duty` is per player |
| 2026-12-02 | Starting reward weights | score ±1, result +1/0/−1, progression 0.002 per m, shot 0.05 × xG, own_third_loss −0.03, duty 0.002 per step | Values from `docs/training_plan.md` §2.3, which calls them starting points to tune |
| 2026-12-02 | Progression counts backward movement as negative, and only in open play while we keep the ball | No pay on restarts, on the goal step, or while they or nobody have it | Judgment call: stops paying for moving the ball back and forth; restarts and goals teleport the ball |
| 2026-12-02 | "Our third" for the turnover penalty | Ball x < −18 m | Judgment call: pitch runs −55 to 55 m, one third is about 36.7 m |
| 2026-12-02 | xG proxy for the shot term | (angle the goal mouth covers ÷ 90°)², from the shooter's position: 6 m 0.49, 11 m 0.17, 20 m 0.05, 30 m 0.02 | Invented starting formula, not fitted to any data; the plan only says "distance/angle table" |
| 2026-12-02 | Fixed: `rewards_video.py` never counted shots | Read the script's kick log length before `script.actions()`, not after | First run gave shot = 0 on an attack that scored; after the fix shot = 0.002 and 0.006 |
| 2026-12-02 | Result: reward totals on 3 recorded scripted 3v3 attacks | Seed 1: 0.020 (no goal). Seed 2: 1.136 (goal; progression 0.134, shot 0.002). Seed 3: 0.142 (no goal; progression 0.137, shot 0.006) | `rewards_video.py --seeds 1 2 3` on Ro's machine, rendered runs. Rendered runs don't replay headless ones |
| 2026-12-02 | Result: at weight 0.05 the shot term is negligible next to progression | 0.002 to 0.006 per attack vs about 0.13 | Same run as the row above |
| 2026-12-02 | Shot weight raised | 0.05 → 0.3 | Ro's call. At 0.05 the term paid 0.002 to 0.006 per attack against about 0.13 for progression (`rewards_video.py` run). Effect over a full match is an estimate, not measured |
| 2026-12-02 | Added `opp_progression`: the ball progression of the opponent counts against us | 0.002 per m, same formula as `progression`, while they keep the ball in open play | Ro's call. Reason: `progression` alone pays for having the ball whoever is on top (estimated 2 to 3 per match, not measured). Checked on made-up states only; not yet seen in a game, because the 3v3 scene ends when they win the ball |
| 2026-12-02 | Added `pass`: a pass of ours reaches a teammate, at a low weight | 0.002 per pass (first proposal 0.01 dropped) | Ro's call. 0.01 times an estimated 100 to 300 passes per match (estimate, not measured) could outweigh goals; forward passes are already paid by `progression`. Checked on a made-up sequence: pays on a pass, not on the same player's touches or on a regain |
| 2026-12-02 | Result: totals with the new weights on the same 3 recorded scripted 3v3 attacks | Seed 1: 0.020 (no shot, no pass). Seed 2: 1.153 (goal; progression 0.134, shot 0.013, pass 0.006). Seed 3: 0.176 (no goal; progression 0.137, shot 0.034, pass 0.006). `opp_progression` 0 in all three | `rewards_video.py --seeds 1 2 3` on Ro's machine, rendered runs. Shot is now 10% to 25% of progression (was 1% to 4%); 3 passes per attack add about 4% |
| 2026-12-02 | Reward module connected to the env wrapper | `OutfieldEnv.step` returns every term of `rewards.py` (keys: score, result, progression, opp_progression, shot, own_third_loss, duty, pass) in place of the `score` placeholder; `OutfieldEnv(rewards=Rewards(...))` sets weights and `duty_scale` | Ro's call. `docs/env_wrapper.md` §6 planned new terms as new keys. Code compiles; **not yet run on the engine** when this row was written |
| 2026-12-02 | In the wrapper a shot is paid when the ball leaves the shooter's foot, not when the button is pressed | Kick event `left_foot` with a shot button | Judgment call: a press that never reaches the ball would otherwise be paid |
| 2026-12-02 | `test_full_match_runs_and_replays` no longer pins the reward keys to `{"score"}` | Checks that `score` is present and every term is `float32[11]` | The old line asserted the placeholder and would fail with the real terms |

## Open (waiting on a person)

- Which reward terms and weights does the team sign off? `docs/env_wrapper.md` says rewards need a team discussion first. Current proposal (Ro): score 1, result 1, progression 0.002, opp_progression 0.002, shot 0.3, own_third_loss −0.03, duty 0.002, pass 0.002. **Team**.
- Duty bonus size: the keeper reward pays 0.005 per step, the plan says 0.002 for outfield players. One scale or two? **Ro and Bernard**.
- `test_equivalence` fails on Linux: record reference files per platform, or keep the test Mac-only? **Tejas**.
- Add the OpenGL conda packages to `environment.yml` and `docker/Dockerfile`? **Tejas**.
- The 3 wrapper tests that depend on how a random match unfolds: rewrite them to force the situation? **Rolando**.
- GitHub collaborator invite: `docs/CONTEXT.md` says `crc9983` was not found; Ro's handle shows as `crc9983-cell`. **Tejas**.
- Shots taken by the game's AI while it plays the ball for us (`ai_on_ball`) are not seen by the wrapper's kick log, so the `shot` term stays 0 in that phase. Detect them, or accept it? **Ro and Rolando**.
