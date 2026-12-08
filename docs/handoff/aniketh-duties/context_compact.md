# Context (paste this as the first message of a fresh chat)


**Repo / branch.** Tejas's football RL project; branch from `origin/attack-run`. Work on your own
branches: `duty-overlap`, then `lever-offset`, then `duty-sweeper` (each fresh from
`origin/attack-run`). Your seeds: 7300-7999, and 8101-8999 for the sweeper.

**Project in three lines.** Patched Google Research Football, 11 v 11, players run by the game's
own AI; a manager AI picks tactics. To give it real playstyles we add per-player duties to the C++
engine (`upstream/third_party/gfootball_engine/`), callable as `env.unwrapped.<call>("left", ...)`.
Every duty: off by default and inert when off; tested on the same game moment with and without it
(`manager/situation_replay.py`), then in whole matches.

**Why this job exists.** Real playstyles need full-backs that overlap, and `set_position_offset`
(where a player stands, separately in attack and defence) was never tested; when we tested marking,
three engine rules pulled the player back, so expect the same.

**The job.**
1. Overlapping full-back: new `set_overlap(side, full_back, winger)`: when that winger has the ball
   in their half, the full-back sprints past him on the outside; back when we lose it. Closest
   example in the engine: `set_counter` (movement override in default_def/mid/off.cpp).
2. Test `set_position_offset(side, player, attack=(dx, dy), defend=(dx, dy))` with left-back
   profiles (stays home = control, attacking 15 m, inverted 10 m) and a deep striker; fix the engine
   if he does not go there.
3. Sweeper keeper: new `set_sweeper(side, on, margin_s=0.3)` in the engine; the game AI keeper
   rushes out (`ApplyKeeperRush()`) for a ball in behind, ported from `manager/sweep.py` on `origin/ppo`.
   Test it in the all-AI env (`manager.situation_replay._env`), NOT `AIManagerEnv` (its keeper is Python).
   Own brief and plan: `brief_sweeper.md`, `plan_sweeper.md`.
Each: situation replay with a pass mark written and frozen first; overlap also whole matches
(copy `manager/press_noslide_check.py`).

**Pass marks (proposals, Tejas's call).** Overlap: full-back ahead of the ball in 3 s up by
> 2.5 SE; whole matches: shots against not up by > 2 SE. Offset: position moves by > 2.5 SE and
ends within 3 m (stays-home must not move: the control).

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

Sweeper pass marks and its own traps: `brief_sweeper.md` sections 3-4.

Full detail: `docs/handoff/aniketh-duties/brief.md`. Steps: `docs/handoff/aniketh-duties/plan.md`.


## Status update 2026-12-08 (read before this brief; it overrides older slot numbers)

- Real slots (`manager/slots.py`, both teams): 0 GK, 1 full-back A, 2 CB A, 3 CB B, 4 full-back B,
  5 mid A, 6 holding mid, 7 mid B, 8 winger A, 9 striker, 10 winger B. Overlap pairs 8→1, 10→4.
  The scenario role labels do not match these (slot 2 is labelled CF, 9 CM, 5 CB); the engine read
  routines from the labels. `set_position_roles(side, True)` (attack-run a9bda37) fixes it and is
  being tested in whole matches (`runs/roles_matches/`); if it passes, every arm must switch it on.
- Current state of every lever and the reporting / no-hallucination rules: `docs/HANDOVER.md`.
