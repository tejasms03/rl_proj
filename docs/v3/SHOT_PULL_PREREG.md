# Shot pull test: pre-registration (written 2026-12-10, before any match)

Asked for by Tejas, 2026-12-10, after his demo game today (1-1): Barca's 9 shots gave 1 goal, 6 went wide,
all low, from 12-17 m (logs/match_20261210_115130.npz). 3 of the 6 wide shots were taken at a sprint.

## The change (one thing only)
Engine switch `RL_SHOT_PULL` (team bitmask, off by default; 2 = right team = Barca). Inside the box
(16.5 m from the goal line) an AI shot takes 10% of its direction from the shooter's facing instead of 30%
(elizacontroller.cpp, the line after the aim noise). Nothing else changes. The 9 Dec finishing fix v1
changed this together with the post target (3.5 -> 3.2 m) and scored less against a keeper on his line
(-0.05 +- 0.02 per attempt); this test isolates the pull.

Engine pin `ops/local/engine_pull` (today's source: jockey7 + shot log + title card + this switch).

## Checks, in order
A. Inert: switch unset, `manager.marking_check --inert-trace` vs `engine_clasico` must be identical.
B. Matches: Barca = gegenpress V2 (demo) (`gegen2_last`) vs the human-like bot, demo settings
   (`manager.human_bot_screen.run_match`: difficulty 1.0 both, jockey and open-goal levers on Barca,
   RL_OFFSIDE_AWARE=2). Seeds 19601-19640, each played with the switch off and on (paired, n = 40).

## Pass marks (fixed now)
- PASS: Barca goals per match, on minus off, > +2 SE (paired over 40 matches).
- GUARD: the bot's goals per match, on minus off, not above +2 SE (Barca must not get worse at the back).
- Reported, no mark: Barca shots per match, wide shots per match, share of shots wide.
  Shots are detected from the ball (speed toward goal > 12 m/s within 38 m after a Barca touch);
  wide = crossed the goal line outside the posts (|y| > 3.66 m) or over the bar.

## What each outcome means
- PASS and GUARD hold: the demo command gets `RL_SHOT_PULL=2` and `engine_pull`.
- PASS fails: the sprint pull is not why Barca misses against the bot; the demo stays as it is.

Not run: the 9 Dec finishing drill (`finish_drill.py` no longer exists on any branch or folder).
