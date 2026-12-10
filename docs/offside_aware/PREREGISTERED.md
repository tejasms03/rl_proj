# Offside-aware screen — pass marks, written 2026-12-09 before any match of this screen

Lever: RL_OFFSIDE_AWARE=2 (right team: passer skips a mate beyond the offside line - 0.3 m; runners hold 1.5 m
onside instead of 0.08 m). Engine pin ops/local/engine_offside1 (lib sha a5b5b2c8eece2db3); with the lever off
it is identical to engine_jockey4 (inert check, 2 seeds x 1500 steps, 2026-12-09).
Seeds 18001-18040, paired (same seed both arms). Mean ± SE over matches of the paired difference aware − off.

PASS (all three):
1. Barca offsides per match: aware − off < 0 by more than 2 SE.
2. Barca goals per match: aware − off not below 0 by more than 2 SE.
3. Barca seconds on the ball within 25 m of our goal: aware − off not below 0 by more than 2 SE.
If 1 passes but 2 or 3 fails: the lever trades attack for fewer offsides -> not put in Tejas's game; report where.
If offsides in the off arm average under 0.5 per match: the AI-only set-up does not reproduce his games
(his recordings: 30 Barca offsides in 7 matches); then the screen cannot judge it -> say so, and the test moves
to his own games (a list item for him).
