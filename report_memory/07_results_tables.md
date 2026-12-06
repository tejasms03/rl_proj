# 07: All measured results, as tables (Experiments and results)

All measured by the team on laptops (CPU). "Seeds" = game random seeds; evaluation seeds never overlap training seeds. Small samples are flagged.

## E1. Engine switches

| Measurement | Without | With |
|---|---|---|
| Network-controlled keeper, shots from 20 m conceded (`keeper_auto_save`) | 20/20 | 0/20 |
| 3-attacker drill, game AI on the ball, goals per 100 (`ball_magnet`) | 0 | 8 |
| 40 m long pass reaches teammate, stat 0.3 vs 1.0 (`skill_stats`) | 100% vs 100% | 50% vs 100% |
| 40 m high pass reaches teammate, 0.3 vs 1.0 | — | 36% vs 100% |
| Shots from 21 m off target, 0.3 vs 1.0 | 18% vs 19% | 49% vs 16% |
| 1v1 attacker scores vs poor vs good tackler | 15% vs 15% | 20% vs 9% |
| Game AI vs game AI, goals per match (original physics vs ours) | 2.19 | 2.00 (within noise) |

## E2. Duty lab (hand-scripted duties, 11v11, 12 seeds): 18 of 21 work

See full table in 03_engine_and_tools.md. Headline: hold the line 9% → 91% in position; mark 13% → 48%; press balls won 1 → 7; support passes received 5/12 → 18/22. Failed: screen lane, arrive in the box, third-man run.

## E3. PPO core verification

| Task | Pass mark | Result |
|---|---|---|
| CartPole (500k steps) | ≥ 475 | 482.7 |
| ToyKick | ≥ 0.85 | 0.972 |
| ToyUneven | ≥ 90% | 100% (control 0%) |
| Empty-goal striker (50k steps) | ×3 | 8.5 → 104.6 goals / 1,000 steps |

## E4. Three attackers, one shared network (`academy_3_vs_1_with_keeper`)

| Setup | Goal share per episode (start → end) |
|---|---|
| Magnet off, goal reward | ~0% → ~0% (fails) |
| Magnet off, + checkpoint reward | 0% → 0% (fails) |
| `ball_magnet`, + checkpoints, 300k steps | 1% → 23% peak → 11% (unstable) |
| `ball_magnet`, + checkpoints, lr 2.5e-4 annealed, 517k steps | **4% → 90%** (eighths: 5, 16, 62, 78, 81, 86, 87, 89%) |
| Game AI on ball, network off-ball only, goal reward only | 8% → 16% → 3% (fails) |

Caveat: these runs did not yet vary the seed between episodes; rerun pending.

## E5. MAPPO trainer

| Check | Result |
|---|---|
| Mock task, 150 updates (70 s) | 26.8 of ~27.6 attainable |
| 3v3 update time (4 games × 100 steps) | ~6 s, ~900 steps/s |
| Real-game learning curves | not yet run |

## E6. Environment speed

| Scenario | 1 game | 8 games total |
|---|---|---|
| 11v11 | ~310 steps/s | ~1,180 steps/s |
| 3v3 | ~560 steps/s | ~1,940 steps/s |

## K0. Keeper v1-v3 (keeper group's evaluation: goals conceded per attack)

| Keeper | Shots | Through balls | Crosses |
|---|---|---|---|
| Untrained | 42% | | |
| v1 (2M steps, shots) | 17% | | |
| v2 (reward fix) | 11%; 19% on 100 seeds | | |
| v3 (all three drills) | 16% | 7% | 13% |
| Game's own keeper | 19% | 2% | 6% |
| v4 (v3 + ball-win reward, magnet off) | — | — | — |
| v4b (same, `ball_magnet` on; magnet on for v3 too) | 24% (v3: 22%) | 7% (v3: 6%) | 12% (v3: 11%) |

v4: the ball-win reward almost never fired (ball won in ~0.2% of attacks; with the magnet off our keeper controlled 0 of 30 loose through balls vs 30/30 for the game's keeper). v4b: ball won in ~5% of attacks, not rising during training. v3 kept as the keeper of record.

Note: K0 evaluations ran before the 2026-12-01 seed fix (each `reset()` replayed the identical game, so per-seed results were 0% or 100%). In the keeper group's through-ball evaluation goals conceded do depend on the keeper: untrained 49% vs 2% for the game's keeper.

## K1. Keeper baselines (save % = saves ÷ (saves + goals); seeds 100/200/300; 20 episodes × 3 seeds per drill, 3 matches × 3 seeds for 11v11)

| | Game's keeper | Random keeper | v3 |
|---|---|---|---|
| Shots drill save % | 48% | 24% | 41% |
| Shots drill goals per episode | 0.23 | 0.52 | 0.33 |
| Through-ball claims per attack (claims don't depend on the keeper; goals conceded do) | 0.65 | 0.62 | 0.62 |
| Cross drill save % | 57% | 60% | 57% |
| Cross drill goals per cross | 0.10 | 0.17 | 0.15 |
| Cross drill claims per cross | 0.27 | 0.00 | 0.00 |
| 11v11 goals against per match | **0.22** | 1.22 | 0.89 |
| 11v11 save % | 78% | 15% | 27% |

## K2. Manager-group trial experiments on the keeper (exploratory, started from v3; not keeper versions, not reviewed by the keeper group; same evaluation as K1)

| Trial | Shots save % | Cross save % | Goals/cross | Claims/cross | Cross on-angle at shot | 11v11 goals/match |
|---|---|---|---|---|---|---|
| A (update 400) | 46% | 50% | 0.20 | 0.00 | 3/16 | 0.78 |
| B (update 400, angle reward) | 53% | 55% | 0.17 | 0.02 | 8/15 | 0.78 |
| C (update 260) | 47% | 73% | 0.10 | 0.02 | 9/13 | 0.78 |
| C (update 400) | 42% | 67% | 0.10 | 0.00 | 8/13 | 1.11 |
| F (behaviour cloning) | 15% | — | — | 0.00 | — | — |
| Game's keeper | 48% | 57% | 0.10 | 0.27 | 7/7 | 0.22 |

Trials D and E (approach reward, weights 0.1 and 0.5): balls won stayed ~5-13 per 50 updates (no effect).

**Observation, not a result of record:** in these trials the drill numbers reached the game's keeper while full matches still conceded ~3.5× as many (0.78 vs 0.22 per match; 9-match samples, so noisy); the likely cause is not claiming crosses and loose balls. The keeper of record for the report is the keeper group's v3 (table K0).

## K3. Final keeper check: v3 vs trial C over 100 matches (keeper group, 2026-12-06)

100 seeds (1001–1100), one 11v11 match per seed (`11_vs_11_stochastic`), both teams at difficulty 0.95, top choice (greedy). Same matches for both keepers, paired by seed (`ppo/examples/eval_keeper` + `ppo/examples/keeper_paired.py`, log `keeper_final.log`).

| | v3 | Trial C (update 260) |
|---|---|---|
| 11v11 goals against per match | 0.75 | 0.68 |
| Save % on shots on target | 44% (133 saves, 58 goals) | 44% (121 saves, 53 goals) |
| Claims per match | 0.02 | 0.02 |

Pass mark set before the run: a keeper wins if the goals difference is beyond 2 SE or the save % interval excludes 0.

- Goals per match, trial C − v3: −0.07 ± 0.13 (within 2 SE)
- Save %, trial C − v3: +0.001, 95% interval −0.11 to +0.12 (includes 0)

**Result: no difference, so v3 stays the keeper of record.** This replaces the 9-match 0.89 vs 0.78 comparison above. The game's keeper was not in this run, and the settings differ from K1 (difficulty 0.95 on both sides), so 0.75 is not directly comparable to K1's 0.22.

## M1. Tactic check: rule-based team, six tactics fixed per match vs the game's AI (32 matches each, 2026-12-02)

| Team | Goal diff | Goals for | Goals against | Shots for–against | Possession | Balls won back | Defend at (m from our goal) | Back line (m) | Width in possession (m) | Duty met |
|---|---|---|---|---|---|---|---|---|---|---|
| AI team (reference) | +1.03 ± 0.22 | 1.4 | 0.3 | 4.4–1.4 | 65% | 25.0 | 50.9 | 44.8 | 38.8 | — |
| high press | −0.16 ± 0.22 | 0.6 | 0.8 | 1.4–2.7 | 66% | 21.8 | 43.6 | 41.6 | 26.0 | 79% |
| low block | +0.19 ± 0.21 | 0.8 | 0.6 | 1.5–3.8 | 66% | 23.6 | 35.5 | 21.8 | 26.5 | 86% |
| possession | +0.03 ± 0.16 | 0.9 | 0.9 | 1.7–3.2 | 64% | 23.5 | 41.0 | 33.1 | 55.9 | 75% |
| counter | −0.19 ± 0.24 | 0.7 | 0.9 | 2.3–2.8 | 63% | 20.7 | 41.6 | 32.5 | 30.1 | 83% |
| wing play | +0.06 ± 0.18 | 0.7 | 0.7 | 1.8–2.9 | 63% | 24.9 | 41.7 | 33.9 | 55.1 | 84% |
| false nine | +0.00 ± 0.25 | 0.8 | 0.8 | 1.6–3.4 | 67% | 23.0 | 40.7 | 31.5 | 30.7 | 86% |

0 of 15 tactic pairs differ in goal difference by > 2 SE. Shape differs clearly (back line, width); results don't.
