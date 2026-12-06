# Manager: plan to start training (v1), then v2 and v3

*Written 2026-12-02. Commands run from `~/projects/rl_ppo` with `PYTHONPATH=.` and `~/miniconda3/envs/grf/bin/python` (written `py` below).*

## Phase A — BLOCKER: a team worth managing

1. Read the round-4 rerun (already running): `cat runs/tactic_check_v4/summary.md runs/loss_diag_v4/summary.md`
   - See: 7 rows (ai + 6 tactics) × 16 matches, and 4 rows in the loss table.
2. Compute, for every pair of tactics, the goal-difference gap and its standard error: `py -m manager.tactic_gaps runs/tactic_check_v4/matches.jsonl` (new script, ~40 lines).
   - See: a 15-row table, one line per pair, with the gap, its SE and a ✓ when the gap is > 2 SE.
3. Decide (you): accept the team for manager v1 or do another round on it. The pass mark is below.

## Phase B — does the best tactic depend on the situation? (cancels the plan if not)

4. Run the tactic check on the two other difficulty levels:
   `py -m manager.tactic_check --seeds $(seq 1 16) --scenario 11_vs_11_easy_stochastic --out runs/tactic_easy`
   `py -m manager.tactic_check --seeds $(seq 1 16) --scenario 11_vs_11_hard_stochastic --out runs/tactic_hard`
   - See: `summary.md` in each folder, 7 rows × 16 matches.
5. Make the tactic × opponent table (goal difference per cell): `py -m manager.tactic_matrix runs/tactic_easy runs/tactic_check_v4 runs/tactic_hard` (new script).
   - See: 6 × 3 table, best tactic marked per column.
6. Measure whether the best tactic depends on the score: from the same matches, goal difference per tactic split by game state at each 10 s window (level / ahead / behind) (`manager.tactic_matrix --by-state`).
   - See: 6 × 3 table (tactic × state), with counts per cell.

## Phase C — the manager environment (code)

7. Write `manager/env.py`: `ManagerEnv(scenario, seed)` wrapping `OutfieldEnv(sampler=None, config={"ball_magnet": True})` + `ScriptedTeam`.
8. Decision points: every 100 steps (10 s) and at every change of `game_mode` from 0 (restart).
9. Action (v1): one of the 6 presets (`instructions.PRESETS`), turned into the [11, 85] block with `instructions.preset(...)` + `instructions.encode(...)`, passed as `env.step(a, instructions=block)` until the next decision.
10. Observation (v1, ~30 numbers): score diff, minutes left, current tactic one-hot (6), and over the last window: possession share, shots for/against, balls won back and where, mean ball x, our losses in our half, their passes, their long-ball share, their back-line height.
11. Reward per decision: goals for − goals against during the window, + 0.1 × (shots for − shots against), − 0.05 if the tactic changed; + result (+1 / 0 / −1) at full time. (The 0.1 and 0.05 are starting values, not measured.)
12. `info["dt"]` = env steps since the last decision (the PPO core already discounts by γ^dt).
13. Write `tests/test_manager_env.py`: decisions every 100 steps or at restarts; summed goal rewards = final goal difference; dt sums to 3000; an instruction change reaches `info["plan"] == "given"`.
    - See: `py -m pytest tests/test_manager_env.py` passes.
14. Time one manager episode: `py -m manager.env --bench`.
    - See: seconds per match and decisions per match (measured, not estimated).

## Phase D — let the PPO core take a manager action

15. ~~Check whether `ppo/` accepts a head other than move/speed/ball/defend.~~ **Checked 2026-12-02: it does, no change needed.** `MLPActorCritic(obs_dim, head_sizes={"tactic": 6}, power=False)`; `ActionDist`, `RolloutBuffer` and `Runner` take the heads from `head_sizes` / `obs["masks"]`; `kick_mask` only applies when a `"ball"` head exists. `ppo/envs.py` `ToyUneven` (one head, uneven gaps via `info["dt"]`) already passes the sanity check (100% vs 0% control).
16. `ManagerEnv` follows `ToyUneven`'s interface: `obs = {"actor": float32[1, D], "present": [True], "masks": {"tactic": bool[1, 6]}}`, `info["dt"]` per decision.
    - See: `py -m ppo.examples.sanity uneven` still passes (run after the current matches finish).

## Phase E — baselines, then train manager v1

17. Baseline M0 = the best fixed tactic per opponent (from step 5).
18. Baseline "random switcher": a random tactic at each decision, 16 seeds × 3 opponents: `py -m manager.eval --policy random`.
    - See: goal difference per opponent.
19. Train: `py -m manager.train --opponents 11_vs_11_easy_stochastic 11_vs_11_stochastic 11_vs_11_hard_stochastic --envs 8 --run-dir runs/manager_v1` (new script on `ppo.Trainer`, opponent drawn per match).
    - See: `runs/manager_v1/log.jsonl`, episode return rising; share of each tactic chosen, logged per update.
20. Evaluate on held-out seeds (101–200), 100 matches per opponent: `py -m manager.eval --checkpoint runs/manager_v1/checkpoints/manager_latest.pt`.
    - See: goal difference vs M0 and vs random, per opponent, with SE.

## Phase F — v2: direct individual players

21. Decide (you, as owner of the duty definitions): freeze the instruction block and write the duty-combination rules (`docs/env_wrapper.md` open items 1, 2, 4).
22. Action v2: keep the tactic choice, add "change one player's duty" (player × duty from the v1 lists) and the three v1 dials (line height, press trigger, width) as nudges of ±0.2.
23. Fix the presets that don't differ (wing play vs possession, counter vs false nine) before using them as v2's starting points.
24. Train v2 from v1's weights; pass mark: beats v1 on varied opponents.

## Phase G — v3: substitutions and set pieces

25. Check that mid-match archetype swaps still work through the wrapper (engine feature from Phase 0, untested via `OutfieldEnv`).
26. Substitutions as an action: swap one player's archetype, at most 5 per match, only at restarts.
27. Set pieces: the I5 block is all zeros in v1 and the scripted team has no set-piece routines; both need building before v3 can choose them.
28. Train v3 from v2; pass mark: beats v2.

---

## What each phase produces

| Phase | Produces |
|---|---|
| A | A yes/no on the scripted team, and which tactic pairs differ in goal difference |
| B | The tactic × opponent and tactic × game-state tables: whether there is anything to switch between |
| C | `manager/env.py` + tests; measured seconds per match |
| D | A PPO core that takes a 6-way head |
| E | Manager v1 weights; its goal difference vs M0 and vs random |
| F, G | v2, v3 weights and their comparisons |

## Pass / fail

- **A:** at least one pair of tactics differs in goal difference by > 2 SE. (The earlier bar, within 0.5 goals of the AI team's +1.4, is your call to keep or drop at step 3: in round 3 the best tactic was +0.6.)
- **B:** the best tactic is different in at least one column (opponent or game state), with the gap > 2 SE.
- **E:** manager v1's goal difference beats M0's by > 2 SE over 100+ matches per opponent (the CONTEXT §10 pass mark: M1 beats M0).

## Where the plan stops itself

- **After step 2:** if no pair of tactics differs by > 2 SE, stop. A manager can't learn to choose between tactics that give the same result; fix the team or the presets first.
- **After steps 5–6:** if one tactic is best against every opponent and in every game state, stop before Phase C. Manager v1 would only learn to pick that tactic, and its answer is already known: M0. The next step would then be opponents with different styles, which needs our team playable on the right side (the wrapper is left-side only in v1).
- **After step 20:** if v1 doesn't beat M0, don't start v2. Report it (CONTEXT: every failed rung is reported).

## What could eat the time

- **Stalemates against the game's AI:** a passive team let the AI hold the ball for 210 s (seen 2026-12-02); any new tactic or manager action can bring it back. Watch possession < 20% in a match.
- **Match speed:** one scripted match took 17.5 s before the support/defence fixes and 36.4 s after (single process, measured). Training throughput on 8 processes is not measured yet (step 14).
- **Small samples:** 16 matches per cell gave SEs of 0.1–0.4 goals; differences smaller than that need more matches.
- **Engine traps already hit:** one engine per process; identical games on every reset (fixed 2026-12-01); magnet off breaks receiving (`ball_magnet` needed).

## Deliberately not in it

- **A trained outfield network.** The manager trains on the scripted team (CONTEXT §8). Switching to the learned team comes after it exists.
- **Self-play / learned opponents.** Only the game's AI at three difficulty levels.
- **The keeper.** The game's keeper throughout.
- **Cloud machines.** Phases A–E run on the laptop. Whether that is enough for E is decided by step 14's measurement.
