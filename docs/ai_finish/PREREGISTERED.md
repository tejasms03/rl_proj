# AI finishing fix: pre-registered pass marks (written 2026-12-09, before any counted run)

Switch: `RL_AI_FINISH` team bitmask (off by default; `play_gamepad --ai-finish` sets 2 = the AI team).
Asked for by Tejas, 2026-12-09: weaker run-direction pull in the box, aim a little inside the post,
open goal never falls back to a pass, penalties on target, and "don't make it so strong".

## Why (measured before the change)
- Human games, 9 Dec (17 full recordings): Barca shots under 16 m: 18, goals 0, 16 aimed outside the post.
- Finishing drill (GRF_LOG_SHOT, 192 attempts per keeper case, 12 reps x 16 spots):
  keeper on his line 0.23 +- 0.03 goals per attempt; open goal 0.78 +- 0.03.
  Missed aims moved 1.94 m on average by the run-direction pull.
- Penalty code aims uniform in +-5 m; posts at +-3.66 m, so 27% of planned penalties are wide.

## What changes with the switch on
1. Inside 16.5 m of the goal line the run-direction pull is 0.1 (was 0.3).
2. Post target y = +-3.2 m (was +-3.5).
3. Open-goal shot queued -> no pass is queued behind it.
4. Penalty aim uniform in +-3.0 m (was +-5); power unchanged (0.4 to 1.0), so the keeper can still save.

## Checks, in order (n, seeds, arms fixed now)
A. Inert: switch unset vs the engine_shotlog pin (same source without the switch):
   `manager.marking_check --inert-trace/--compare` and the policy-player trace must be identical.
B. Drill, paired seeds (same 384 jobs as before, `finish_drill.py`), off vs on (RL_AI_FINISH=1, drill attacks left):
   PASS 1: keeper on line, goals per attempt on minus off > 2 SE (paired over 192 attempts).
   PASS 2: open goal, goals per attempt on minus off > 2 SE.
   CEILING 1 (not too strong): keeper on line with it on <= 0.50 goals per attempt.
C. Matches, 40 paired seeds 18301..18340, AI vs AI (left built-in 1.0; right gegen2_last, jockey all,
   open goal, offside aware, both difficulties 1.0), off vs on (RL_AI_FINISH=2):
   PASS 3: right-team goals per match on minus off not below -2 SE (paired over 40 matches).
   CEILING 2: right-team conversion of shots taken under 16.5 m with it on <= 0.30
   (real football: roughly 0.12 to 0.15 for shots inside the box).
D. Penalties: code check only (penalties are too rare to count in 40 matches): every planned
   penalty aim is inside the posts (+-3.0 < 3.66); keeper still saves weak shots.

Result: ships (as an off-by-default switch, then on in play_gamepad if Tejas likes it in a game)
only if A, PASS 1-3 and both ceilings hold. If PASS 2 fails alone (open goal already 0.78),
report it as a lean, not a pass. Results go in docs/ai_finish/RESULT.md; this file is not edited.
