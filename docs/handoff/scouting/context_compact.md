# Compact context: scouting + readability job (paste into a fresh chat first)

Repo `github.com/tejasms03/rl_proj`, branch `ppo` → make branch `scouting`. Full brief:
`docs/handoff/scouting/brief.md` (read it; this page is the summary). Steps:
`docs/handoff/scouting/plan.md`.

**Project.** Patched Google Research Football, 11 v 11, 0.1 s per step, 3,000 steps per match. A
manager picks one of six tactics (high_press, low_block, possession, counter, wing_play,
false_nine) every ~10 s. Rule-based team: `manager/scripted_team.py` `ScriptedTeam(dials=True)`
+ `FixedPlan(name)`. Two teams in one match: `outfield/env/two_team.py` `TwoTeamEnv`; loop
example: `manager/style_matrix.py` `play()`.

**Why.** Countering the opponent's style beat the best fixed tactic by +0.25 ± 0.12 goals/match
(2.1 SE, cross-validated, confirmation pending). The manager must read the style from play.

**Job.** (1) `manager/scouting.py`: `Scout(window=300)` with `reset()`, `update(raw)`,
`features() -> float32[K]`, `valid()`, `FEATURE_NAMES`; input = our side's raw obs only. (2)
`manager/readability.py record|fit`: 6 styles × 20 matches, opponent fixed style on the right,
our tactic random per match, seeds from 1001, one row per 300-step window; fit numpy nearest
centroid + softmax regression, split BY MATCH 70/30. (3) `tests/test_scouting.py` with fake raw
dicts. (4) `runs/readability/REPORT.md` + `PREREGISTERED.md`.

**Pass marks (proposed, owner's call).** Shuffled labels ≈ 17%; 6-class ≥ 80%; else 5-class
(possession + wing_play merged) ≥ 80%; if both fail, retry at 600-step windows.

**Traps (each one has bitten this project or is easy to miss).**
1. Never read the opponent's plan: no `env.sides[1]`, `info`, `plan`, `sampler`, `obs`. Raw only.
2. Split and compute SE by match, never by window.
3. Our tactic must vary per match; show a tactic × style count table.
4. Their goal is at x = +54.4 m in our view; their height = 54.4 − x. Low block must come out
   deeper than high press. Keeper by role (`right_team_roles == 0`), not row 0.
5. Open play only (`game_mode == 0`); window valid if ≥ 50% open play.
6. Use `outfield/env/possession.py` `Possession()` (1 s memory); raw owner flickers.
7. Always `PYTHONPATH=upstream:.`; check `gfootball` imports from `upstream/`. The wrong engine
   freezes the right team and favours the left by ~0.9 goals.
8. Opponent always on the right.
9. Don't compare numbers with the macOS machine (Linux not bit-identical).
10. Don't tune on the test set; say if you did.
11. Expect possession vs wing_play confusion (same shape measured).
12. Don't edit scripted_team.py, style_matrix.py, env.py, outfield/, upstream/, ppo/, grf_tools/,
    docs/DECISIONS.md. Decisions go in `docs/handoff/scouting/DECISIONS.md`.
13. No AI attribution lines in commits. Push only to `scouting`.

Units: metres = raw x × 54.4, y × 83.6; `ball_direction` × 10 = per second. numpy only (no
scikit-learn in the `grf` env).

## Status update 2026-12-08

Unchanged by today's lever work. Note for any 11 v 11 work: the scenario's role labels do not match
the formation slots (`manager/slots.py`; details in `docs/HANDOVER.md` §4 on `attack-run`), so
anything keyed on role labels picks the wrong player.
