# 03: The patched game engine and tools (Methodology + Experiments)

Base: **Google Research Football 2.10.2** (C++ engine + Python env), built for macOS arm64. Every change has an on/off **switch**; with all switches off the game matches the original **exactly** (checked by automated equivalence tests over 3 full matches). Physics was **frozen as `v1.0`** before training, because changing physics after training starts makes trained agents obsolete.

## What was changed (before this week: Oct-Nov)

- **Ball physics:** realistic flight, spin, grass; "game pace" tuned to feel like modern FIFA / EA FC.
- **Kicks:** agent-controlled kick power (0-1) with an assist level; new kick types (curl shot, chip, through ball).
- **Player archetypes:** 19 profiles (target man, false nine, ball-winning midfielder, sweeper keeper, ...) with equal stat budgets, swappable mid-match.
- **Situational accuracy:** shooting under pressure is harder.
- **Human play for demos** (off in training): PlayStation controller, spectator mode, custom kits, replays.
- **Testing suite:** build smoke test, equivalence with upstream, determinism, save/restore, physics measurements.

## Changes and measurements in the last two weeks

| Date | Change | Measured effect |
|---|---|---|
| 2026-11-23 | **Action set v4** (29 actions): v3 + `builtin_ai`, `keeper_rush`, `pressure`, `team_pressure` and releases | Needed for press duties and the "AI plays the ball" shortcut |
| 2026-11-23 | **`keeper_auto_save`** switch: a keeper our network controls uses the game's own dive/catch logic | Shots from 20 m: **20/20 conceded without the switch, 0/20 with it**. Movement with no shot coming unchanged (8.4 vs 8.8 m in 2 s). Discovered because a network-controlled keeper could not save at all (the save logic only ran for the game's own AI keeper). |
| 2026-11-23 | Step length fixed at the game default: **0.1 s per step** | Fastest player 0.80 m per step (8 m/s) |
| 2026-11-23 | **No retune of the game's AI** on our physics | 2.00 goals/match on our physics vs 2.19 original (within noise); shots fewer (5.4 vs 9.8 per match) |
| 2026-11-24 | **`skill_stats`** switch: passing, finishing, heading, tackling stats change outcomes | Before: only pace, acceleration, strength, dribbling and shot power affected play. With it, low (0.3) vs high (1.0) stat, 80 runs each: 40 m long pass reaches teammate **50% vs 100%** (off: 100/100); 40 m high pass **36% vs 100%**; shots from 21 m off target **49% vs 16%** (off: 18/19); a 1v1 attacker scores vs a poor/good tackler **20% vs 9%** (off: 15/15) |
| 2026-11-30 | **`ball_magnet`** switch (see 06_manager_group.md) | Fixes players moved by our network not receiving passes: AI-on-ball 3-attacker drill **0 → 8 goals per 100** episodes |
| 2026-12-01 | Fresh random seed and team processing order every game | Bug: every reset replayed the identical game (no variety in training). Also, one internal engine setting decided keeper-vs-striker races by seed parity; now varied per game |

## Training engine settings (current)

Action set v4, 0.1 s steps, v1.0 physics, kick power on, global magnet off, `keeper_auto_save` on, `skill_stats` on; `ball_magnet` on for the training runs reported this week.

## Speed

| | Value |
|---|---|
| Original game, random actions, academy drill | ~840 steps/s (1 game) |
| Wrapper, 11v11, 1 game / 8 parallel (10-core Mac) | ~310 / ~1,180 steps/s |
| Wrapper, 3v3 scene, 1 / 8 parallel | ~560 / ~1,940 steps/s |
| PPO training, 3 attackers, 8 games | ~150 steps/s |
| MAPPO, 3v3 attack, 4 games × 100 steps | ~6 s per update (~900 steps/s collection) |

The wrapper's own work is ~10% of a step; the engine is the bottleneck.

## The duty lab (before this week; key evidence for feasibility)

Hand-written scripts for every duty, each tested in full 11v11 scenes, **12 seeds, same seed with and without the instruction** ("before" = game's AI, "after" = scripted duty). **18 of 21 duties work; 3 don't.**

| Duty | Before → after |
|---|---|
| Hold the line (back four) | in position 9% → 91%; 7.2 → 0.5 m off the line |
| Hold zone | 76% → 100% |
| Keeper sweeps | 4.3 → 11.5 m off his line; in position 19% → 69% |
| Mark | 13% → 48%; 6.2 → 3.5 m from his man |
| Cover | 10% → 62% |
| Press | balls won 1 → 7; 0.8 → 0.3 s to win it |
| Contain | balls won 7 → 14 |
| Double team | 19 → 19 balls won, twice as fast (2.8 → 1.3 s) |
| Press with cover shadow | balls won 1 → 6 |
| Hold shape | 41% → 100% |
| Rest defence | 22% → 100% |
| Inverted full-back | 0% → 49% |
| Pin their full-back | 17% → 62% in position, but no effect on the opponent |
| Support | passes reaching him 5/12 → 18/22 |
| Width | 0 → 6 of 21 |
| Run in behind | 0 → 3 of 10 |
| Drop to receive | 19/31 → 25/39 |
| Overlap | 0/2 → 8/12 |
| **Screen lane ✗** | their midfielder received 10 → 16 times (worse) |
| **Arrive in the box ✗** | on the spot 8% → 49%, but 1 of 13 crosses reached him either way |
| **Third-man run ✗** | 4/13 → 2/9 |

Lessons: pressing only works as a team job; positional duties are easy, duties that depend on timing with a pass are hard (better learned than scripted).

## Match statistics tool ("does a team play football?")

Added 2026-11-25 by the manager group: per-match metrics for any team (game AI, scripted, or a trained network): cancelled kicks, hand-overs to the game's AI, frozen players, team length/width/spacing by phase, possession (with 1 s memory), pass completion, progress per spell, turnovers in our third, shots for/against, where and how fast we win the ball back, box entries against, goal difference with standard error. Used to sanity-check trained teams beyond goals alone.
