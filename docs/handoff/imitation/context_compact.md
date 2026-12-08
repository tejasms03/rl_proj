# Compact context: imitation job, game AI → MAPPO actor (paste into a fresh chat first)

Repo `github.com/tejasms03/rl_proj`. Work on branch `mappo-of`, and first merge `origin/ppo` into
it.
- Full brief: `docs/handoff/imitation/brief.md` (read it; this page is the summary).
- Steps: `docs/handoff/imitation/plan.md`.

Always run from the repo root with `PYTHONPATH=upstream:.` in the `grf` conda env.

**Project.** Patched Google Research Football, 11 v 11, 0.1 s per step, 3,000 steps per match.
- V3 = a manager network instructing a well-trained team.
- That team is O1's MAPPO (`mappo/`): `Actor` with 5 heads — move 17, speed 3, ball 8, defend 5,
  power Beta — on 960-wide rows from `outfield/env` `OutfieldEnv`.

**Why.** At equal player stats (difficulty 0.95 both), our rule-based team loses to the game AI
−1.18 ± 0.09 goals per match (192 matches). The gap is behaviour:
- balls lost in own half: 12–20 vs 3–8;
- ball won at 35–45 m vs 56–66 m from own goal.

So: copy the AI into the actor, then fine-tune with MAPPO.

**Job.**
1. Merge `origin/ppo` (2 small conflicts; resolution in brief §2.0), then `./build.sh`.
2. `mappo/imitate_record.py`: AI vs AI, `OutfieldEnv("11_vs_11_stochastic", sampler=None,
   ai_on_ball=False, ai_slots=range(1, 11), config={left/right_team_difficulty: 0.95})`. Labels
   come from `env._env.unwrapped.get_last_commands("left")` → `[11, 7]`: function_type,
   use_movement, dir_x, dir_y, velocity, n_choices, external.
3. `mappo/imitate_labels.py` `heads_from_commands(prev, now)` → heads. Left team: move =
   `direction_index(dir_x, dir_y)`, no flip. A kick label only when `n_choices` went up.
4. `mappo/imitate_train.py`: masked cross-entropy into `Runner(presets.get("11v11")).actor`, then
   `runner.save` / `export_actor`.
5. `mappo/imitate_eval.py`: the copy (slots 1–10) vs the untouched AI, 32 matches, behaviour via
   `manager.probe_report.side_metrics`. Controls: random and untrained actors.

**Pass marks (proposals, M1's call; freeze them in `runs/imitation/PREREGISTERED.md` before
playing).**
- **P0, labels sane:** external 0; 0.35–0.47 new choices per player per step; direction match
  ≥ 80% and the flip worse.
- **P1, held-out matches:** move ≥ 60% (±1 sector ≥ 85%); speed ≥ 75%; kick recall and precision
  ≥ 50%; shuffled labels → majority rate.
- **P2, play:** GD vs the AI > −1.18 by 2 SE (stretch ≥ −0.5); random and untrained lose heavily.
  The AI itself gives +0.00 ± 0.22.
- **P3, behaviour:** losses and regain height closer to the AI's than to the rule-based team's.

**Oversights (details in brief §3).**
1. Both difficulties 0.95, always. Defaults are left 1.0 / right 0.6.
2. Engine stale: Python comes from `upstream/`, but C++ comes from the installed package. Check
   `hasattr(gfootball_engine.GameEnv, 'get_last_commands')`; run `./build.sh` after the merge.
3. Frames: left raw = (dir_x, −dir_y). The move head is y-up, so use (dir_x, dir_y) as is.
   Record the left team only.
4. Pair the obs from step t with the commands after step t+1. One step later leaks the answer.
5. Recompute masks without `ai_slots`; recorded masks forbid everything for AI slots.
6. `self.sticky` and the memory columns 85–87 are zero in AI data but not when the actor plays.
   Rebuild them or zero them.
7. Split and compute SE by match, never by step.
8. No tuning on the 9xxx play seeds; pass marks frozen first.
9. `stack_frames=1` and the `11v11` preset's model, so `run.init_from` loads.
10. The label is sticky: one ball label per real kick; skip 10 steps after a kick.
11. A fresh critic can erase the copy in fine-tuning (later).
12. curl_shot, chip, through_ball, pressure, team_pressure and keeper_rush are never labelled, so
    they come out ~0. That's expected.
13. DAgger is possible (engine patch 2026-12-05): config `shadow_commands: 1`, `get_shadow_commands("left")`; only if P1 passes and P2 fails (brief §3.13).
14. The action space may cap accuracy; check the learning curve at 8/16/32 matches.
15. Linux ≠ macOS bit-for-bit; compare means ± SE.
16. Measure disk use after 1 match.
17. Don't touch `upstream/` (except building), `manager/`, `grf_tools/`, `ppo/`, `rl/`,
    `docs/DECISIONS.md`.
18. No AI attribution lines in commits; don't commit `runs/` data or `.pt` files.

## Status update 2026-12-08

Unchanged by today's lever work. Note for any 11 v 11 work: the scenario's role labels do not match
the formation slots (`manager/slots.py`; details in `docs/HANDOVER.md` §4 on `attack-run`), so
anything keyed on role labels picks the wrong player.
