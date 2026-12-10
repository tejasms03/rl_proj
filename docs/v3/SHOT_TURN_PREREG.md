# Shot turn test: pre-registration (written 2026-12-10, before any match)

Asked for by Tejas, 2026-12-10: "backward shots suck the most, let them orient slightly then shoot".

## Evidence before the test
His recorded games, Barca shots within 30 m (n = 61), by the angle between the shooter's run (last 0.2 s) and the
line to goal: running at goal (0-30 deg) 5 of 18 scored, 56% wide; running away from goal (100-180 deg)
1 of 16 scored, 75% wide. The AI shoots when a random roll on its odds passes (elizacontroller.cpp), with no
check on which way the shooter runs.

## The change (one thing only)
Switch `RL_SHOT_TURN` (team bitmask, off by default; 2 = Barca): no shot while the shooter runs away from goal
(more than 90 deg, faster than 1 m/s). He keeps the ball; the roll comes again next time. The random number is
drawn first either way. Everything else as the demo. Engine pin `ops/local/engine_turn`.

## Checks
A. Inert: switch unset, `manager.marking_check --inert-trace` vs `engine_clasico`: identical (checked before this commit).
B. Barca = gegenpress V2 (demo) vs the bot, demo settings incl. RL_AI_FINISH=2 in both arms,
   seeds 20001-20080, off vs on, paired, n = 80. `manager.turn_test`.

## Pass marks (fixed now)
- PASS: Barca goals per match, on minus off, > +2 SE.
- GUARD: bot goals per match, on minus off, not above +2 SE.
- Reported, no mark: Barca shots, wide shots, wide share.

## Meaning
- PASS and GUARD: the demo command gets RL_SHOT_TURN=2 with engine_turn.
- PASS fails: the demo stays. Fewer shots with no fewer wides would say the turn costs the chance.

## Result (2026-12-10, n = 80 paired, seeds 20001-20080)
| Per match | Off | On | On − off | Mark |
|---|---|---|---|---|
| Barca goals (want ↑) | 3.10 ± 0.18 (base) | 2.96 ± 0.18 | -0.14 ± 0.21 | ↘🔴? |
| Bot goals (want ↓) | 0.41 ± 0.07 (base) | 0.33 ± 0.07 | -0.09 ± 0.08 | ↗🟢? |
| Barca shots (want ↑) | 7.29 ± 0.26 (base) | 7.00 ± 0.23 | -0.29 ± 0.29 | ↘🔴? |
| Barca wide shots (want ↓) | 2.00 ± 0.16 (base) | 1.94 ± 0.15 | -0.06 ± 0.15 | ⚪ |

Wide share 27% -> 28%. PASS: FAILS. GUARD: HOLDS. The demo stays. Not measured: how often the switch fired vs the bot.
