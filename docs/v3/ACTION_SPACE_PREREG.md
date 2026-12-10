# Action-space test: pre-registration (2026-12-10, written before any match)

**Question.** Round 1 (team dials only) picked a deep compact block; round 2 (team dials plus
per-player levers) picked a high press. The opponent also changed (engine AI, then the human-like
bot) and the strength (0.95, then 1.0). Does the winner change when only the manager's action
space changes?

**Setup.** `python -m manager.action_space_test` (seeds 19401–19440, 40 paired matches per arm).
Opponent: the engine's own AI with no tactics. Both teams at difficulty 0.95. Today's engine
(pin `ops/local/engine_jockey7`, `RL_OFFSIDE_AWARE=2`), demo squads; jockey and open-goal levers on
for our team in every arm, as in every human_bot_screen run.

| arm | built from |
|---|---|
| `r1_compact` | round 1's winner: own-half factors 0.85 / 0.85 (team dials) |
| `r1_press_high` | round 1's pressing option: press_scale 1.6 (team dial) |
| `gegen2_last` | round 2's winner: team dials + per-player levers |

**Pass mark (decided before the run).** Goal difference per match, `gegen2_last` minus
`r1_compact`, paired over seeds, mean > 2 SE → PASS: with the opponent and strength held fixed, the
bigger action space alone changes the winner.
- FAIL with compact ahead by > 2 SE: the winner depends on the opponent, not the action space.
- Within 2 SE either way: no answer at 40 seeds.

`gegen2_last − r1_press_high` and `r1_compact − r1_press_high` are reported, not scored.
Goals are the screen's numbers (scaled to 3000 steps), as in every human_bot_screen table.

## Result (2026-12-10, 40 of 40 seeds)

Pressing (`gegen2_last`) − `r1_compact` goal difference **−0.48 ± 0.18 (n = 40): FAIL, compact ahead
by more than 2 SE.** Points −0.45 ± 0.19. Compact concedes 0.12 ± 0.05 per match, pressing
0.43 ± 0.10; goals scored are level (1.34 vs 1.17). Against the engine AI the lever-built press is
no better than round 1's press dial (−0.00 ± 0.24). Table: `runs/action_space/summary.md`.
