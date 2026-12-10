# Bait and Break vs gegen2_last against the human bot v2: scoring test (written 2026-12-10, before any match of it)

Why: the shape screen (docs/v3/BAIT_SHAPE.md, seeds 19201-19210) showed Barca goals +1.40 ± 0.59 for bait over
gegen2_last with no more bot goals. 10 seeds were also the seeds bait was adjusted on, so they are not used here.
Run: `python -m manager.human_bot_screen --mode tactics --tactics bait gegen2_last --opps bot --seeds 19301..19340
--out bait_score.jsonl` (demo settings, difficulty 1.0 both, engine_jockey7, RL_OFFSIDE_AWARE=2). bait as committed in c0ded23.
Paired by seed, mean ± SE over the 40 matches, bait minus gegen2_last:
- PASS (bait is better against Tejas's style): Barca goal difference > 0 by more than 2 SE, and bot goals not higher by more than 2 SE.
- FAIL: goal difference < 0 by more than 2 SE. Otherwise: no difference shown (gegen2_last stays the demo tactic).
Also reported: Barca goals, bot goals, points, win / draw / loss, Barca and bot shots.
Check: gegen2_last on these seeds must reproduce flip_smoke's base arm (same settings, deterministic); a mismatch voids the run.
