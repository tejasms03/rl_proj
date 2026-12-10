# AI finishing fix v1: drill result (2026-12-09). FAILS pass 1; screen stopped before the matches.

Engine pin runs/local/engine_finish (lib 98573f3c, commit 1a96c9b). Drill: finish_drill.py, the same 384
paired jobs, switch off vs on (RL_AI_FINISH=1). Mean +- SE over attempts, paired difference.

| Keeper | n | Off | On | On - off | Mark |
|---|---|---|---|---|---|
| On his line | 192 | 0.23 +- 0.03 | 0.18 +- 0.03 | -0.05 +- 0.02 | PASS 1 FAILS (drop > 2 SE) |
| Open goal | 192 | 0.78 +- 0.03 | 0.96 +- 0.01 | +0.18 +- 0.03 | PASS 2 holds |
CEILING 1 holds (0.18 <= 0.50). Inert check A held. Matches (C) not run: stopped to rework.

Shots actually taken with the keeper on his line (ball's real path, not the planned aim):
off 90 shots: 44 goals, 32 saved or blocked, 14 wide. On 90: 35 goals, 35 saved or blocked, 20 wide.

Correction to the diagnosis: the SHOT_PLAN crossing ("aimed outside the post") is the planned
direction before the engine's auto-aim (autoDirectionBias 1.0). Near-post plans were "wide" 78% of the
time but only 8 of 55 near-post shots actually went wide. Human games, ball path: Barca shots from
inside 16.5 m: 8 detected, 2 goals, 6 actually wide (small n; detection by ball speed).
