# Context (paste this as the first message of a fresh chat)

**Repo / branch.** Tejas's football RL project; branch from `origin/attack-run`, work on
`duty-sweeper`. Your seeds: 8101-8999 (8001-8032 were used by the `ppo` sweep test).

**Project in three lines.** Patched Google Research Football, 11 v 11, players run by the game's
own AI; a manager AI picks tactics. To give it real playstyles we add duties to the C++ engine
(`upstream/third_party/gfootball_engine/`), callable as `env.unwrapped.<call>("left", ...)`. Every
duty: off by default and inert when off; tested on the same game moment with and without it
(`manager/situation_replay.py`), then in whole matches.

**Why this job exists.** The engine keeper can rush out (`goalie_default.cpp` about line 162,
`applyRushOut`), but only `humancontroller.cpp` ever calls `ApplyKeeperRush()`, from a gamepad
button. Our trained keeper's Python sweeping rule (`git show origin/ppo:manager/sweep.py`,
`sweep_target`) fires 0.84 ± 0.16 times a match with compact (32 paired matches,
`origin/ppo:runs/sweep/summary.md`).

**The job.** New lever `set_sweeper(side, on, margin_s=0.3)`: in `TeamAIController::Process`, every
step, if the ball is loose and low and its predicted path goes behind our deepest outfield player
within 35 m of our goal and the keeper wins the race by margin_s, call `ApplyKeeperRush()` (it lasts
300 ms: re-apply every step). Then a situation replay (their ball in behind; none vs sweeper) and
whole matches with the engine keeper.

**Pass marks (proposals, Tejas's and your call).** Situation: their shots within 5 s down by
> 2.5 SE; control: keeper first to the ball must rise. Whole matches: goals against not up by
> 2 SE; report shots from > 25 m (lobs).

**Oversights (all in brief.md section 3).**
1. `manager/ai_env.py` uses keeper v3 from Python (`keeper="agent"`): an engine lever on our keeper does nothing there. Use the all-AI `_env` in `manager/situation_replay.py`, or the opponent side.
2. `ApplyKeeperRush` lasts 300 ms; re-apply every step.
3. Three frames: sweep.py scales by (54.4, -83.6) with y flipped; our checks 52.5 and 34/0.42; the engine is already in metres (half-length 55). Port the rule, not the scaling.
4. Wrap env methods once per process (per-match wrapping stacked duties, happened).
5. Whole matches do not replay exactly; never reuse old matches (happened).
6. Stop measures at restarts/goals; check triggers on printed examples (happened).
7. The replay tool prints its own PASS/FAIL; judge by your PREREGISTERED.md (happened twice).
8. Shim first on PYTHONPATH; pinned library; inert check against a reference from attack-run on your machine.
9. SE per match; goals against are rare, use all 128 matches.
10. Pass mark frozen and committed first; both difficulties 0.95; no AI attribution lines; plugged in, lid open.

Full detail: `docs/handoff/bernard-sweeper/brief.md`. Steps: `docs/handoff/bernard-sweeper/plan.md`.

## Status update 2026-12-08

This job moved to Aniketh (branch `duty-sweeper`, status `runs/situations/sweeper/STATUS.md` on that
branch: rule fires, keeper barely moves). Do not start it from this brief. Current state:
`docs/HANDOVER.md` on `attack-run`.
