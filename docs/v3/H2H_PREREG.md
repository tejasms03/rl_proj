# Head-to-head, round-1 compact vs round-2 pressing: pre-registration (2026-12-10, before any match)

**Question.** Played directly against each other, which wins: round 1's compact block (team dials
only) or the demo pressing tactic `gegen2_last` (team dials + per-player levers)?

**Setup.** `python -m manager.h2h_test` (seeds 19501–19540). Both teams are the engine's own AI with
a style applied; difficulty 0.95 each; jockey and open-goal levers on for both teams. Each seed is
played twice with the sides swapped (compact as Barca, then compact as Madrid), so squad and side
cancel. Today's engine (pin `ops/local/engine_jockey7`, `RL_OFFSIDE_AWARE=2`). Real goals (not
scaled). Queued to start after the action-space test (`docs/v3/ACTION_SPACE_PREREG.md`) finishes.

**Verdict rule (decided before the run).** Per seed, compact's goal difference averaged over the
two side assignments; mean over 40 seeds:
- > +2 SE: compact wins head-to-head;
- < −2 SE: pressing wins head-to-head;
- otherwise: no answer at 40 seeds.
Points and won/drawn/lost are reported, not scored.

## Result (2026-12-10, 40 of 40 seeds × 2 sides)

**Compact wins head-to-head:** compact − pressing goal difference **+0.38 ± 0.10 per match (n = 40
seeds)**, beyond 2 SE. Goals 0.70 ± 0.10 vs 0.33 ± 0.07; points 1.66 ± 0.12 vs 0.91 ± 0.10;
compact won 33, drew 34, lost 13 of 80. Table: `runs/action_space/h2h_summary.md`.
