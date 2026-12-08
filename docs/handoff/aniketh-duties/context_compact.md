# Context (paste this as the first message of a fresh chat)

> **Update 2026-12-08 11:40: counter runs (section A, plan phase 2) were built on Tejas's machine**
> (`set_counter(side, player, window_s)` on `attack-run`, inert check passed; situation check running
> there, `runs/situations/counter`). **Skip them.** Your jobs: (B) overlapping full-back and (C) the
> position-offset test. Counter runs stay on Tejas's machine.


**Repo / branch.** Tejas's football RL project; branch from `origin/attack-run`. Work on your own
branches: `duty-counter`, `duty-overlap`, `lever-offset`. Your seeds: 7000-7999.

**Project in three lines.** Patched Google Research Football, 11 v 11, players run by the game's
own AI; a manager AI picks tactics. To give it real playstyles we add per-player duties to the C++
engine (`upstream/third_party/gfootball_engine/`), callable as `env.unwrapped.<call>("left", ...)`.
Every duty: off by default and inert when off; tested on the same game moment with and without it
(`manager/situation_replay.py`), then in whole matches.

**Why this job exists.** The named runner works (`runs/attack_run`: winger in behind 5.7% -> 18.1%,
+0.124 ± 0.028, 29 pairs), but the engine only lets him run in settled possession, so nobody runs
right after we win the ball. And `set_position_offset` was never tested; when we tested marking,
three engine rules pulled the player back.

**The job.**
1. Counter runs: new `set_counter(side, player, window_s)`: listed players sprint in behind for
   window_s after we win the ball (actual possession, not the engine's estimate).
2. Overlapping full-back: new `set_overlap(side, full_back, winger)`.
3. Test `set_position_offset(side, player, attack=(dx, dy), defend=(dx, dy))` with full-back
   profiles (home, attacking 15 m, inverted) and a deep striker; fix the engine if he does not go.
Each: situation replay with a pass mark written and frozen first, then whole matches
(copy `manager/press_noslide_check.py`).

**Pass marks (proposals, Tejas's call).** Counter: our xG in 10 s up by > 2.5 SE; overlap:
full-back ahead of the ball in 3 s up by > 2.5 SE; offset: position moves by > 2.5 SE and ends
within 3 m (stays-home profile must not move: the control). Whole matches: shots against not up by
> 2 SE.

**Oversights (all in brief.md section 3).**
1. Wrap env methods once per process; per-match wrapping stacked every arm's duties (happened).
2. Whole matches do not replay exactly; never reuse old matches (happened).
3. The replay tool prints its own PASS/FAIL; judge by your PREREGISTERED.md (happened twice).
4. `GetBestPossessionTeam()` is an estimate that silently disables code; use actual possession (happened).
5. `forceMagnet` movement ignores the direction you set (happened).
6. Measures must stop at restarts/goals and start when the player could have arrived (happened).
7. "Has the ball" triggers need 5 steps held (happened).
8. Duties near the ball can foul; count free kicks per arm (happened: 26% vs 4%).
9. Shim first on PYTHONPATH; pinned library copy; check `gfootball_engine.__file__`.
10. Inert check against a reference built on your machine from attack-run before your change.
11. Extend `_clear` to remove your lever (levers are not in the saved state).
12. SE per match, never per step; 8 seeds is too few.
13. Pass mark frozen (sha256) and committed before any counted run.
14. Both difficulties 0.95; base shape `STYLES["compact"]`.
15. Don't edit `docs/DECISIONS.md` or others' folders; no AI attribution lines; plugged in, lid open.

Full detail: `docs/handoff/aniketh-duties/brief.md`. Steps: `docs/handoff/aniketh-duties/plan.md`.
