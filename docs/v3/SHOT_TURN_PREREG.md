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
