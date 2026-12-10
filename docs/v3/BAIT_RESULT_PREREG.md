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

## Result (2026-12-10, 40 seeds, paired; runs/human_bot/bait_score.jsonl, not committed)
Determinism check: 40 of 40 gegen2_last matches equal flip_smoke's base arm (seed 19336 reads 8.18 vs 9 only because
the screen scales goals to 3000 steps and that match ran 3300; same 9 goals).
bait minus gegen2_last: Barca goal difference +0.11 ± 0.27; Barca goals +0.06 ± 0.24; bot goals -0.05 ± 0.08;
points -0.05 ± 0.05 (one 1-1-type draw, 0 better / 1 worse); Barca shots -1.41 ± 0.55; Barca xG (detector) -0.50 ± 0.18;
bot shots +0.22 ± 0.18; bot xG +0.09 ± 0.06. W/D/L bait 98/2/0, gegen2_last 100/0/0.
VERDICT: no difference shown. gegen2_last stays the demo tactic. The screen's +1.40 ± 0.59 (10 seeds) was luck.
