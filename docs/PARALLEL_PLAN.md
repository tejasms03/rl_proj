# Parallel plan: engine duties, split across three machines (2026-12-08)

Branch base: `origin/attack-run`. Read `AGENTS.md` and `docs/HANDOVER.md` first: rules, engine
shims, the inert check, situation replay. Each person works on **their own branch** and **their own
seed range**, and touches only their own new functions in the shared engine files (small,
separate additions), so the branches merge cleanly. Tejas's machine merges and runs the
tests that need every piece.

| Who | Machine | Branch | Seeds | Task |
|---|---|---|---|---|
| Tejas | Tejas's Mac | `attack-run` | 6000-6999 | Press (no slide, running), stepping-out fouls, freeze rate; then merge + style re-test + "how to beat each style" table |
| Aniketh | Aniketh's PC | `duty-overlap`, `lever-offset` | 7300-7999 | Overlapping full-back, position-offset test (full-back profiles). Counter runs were built on Tejas's machine (7001-7040 used there). |
| Bernard | Bernard's machine | `duty-sweeper` | 8101-8999 (8001-8032 used by the ppo sweep test) | Sweeper keeper for the engine's own (AI) keepers |

## Rules for every task (same as everywhere in this project)

- Both teams' difficulty set explicitly, 0.95 v 0.95. Run with the patched engine first on
  `PYTHONPATH` (`<engine shim>:upstream:.`), never the installed gfootball.
- Every new lever is **off by default and inert when off**: `python -m manager.marking_check
  --inert-trace X.npz`, then `--compare <unpatched trace> X.npz` must print `INERT: identical`.
  Make your own unpatched reference trace on your machine first (traces differ across machines).
- **Write the pass mark first** (`runs/<name>/PREREGISTERED.md`, dated, committed, sha256 in
  `frozen.sha256`), then run. Mean ± SE over matches (never steps), paired seeds.
- Two checks per duty, in this order:
  1. **Situation replay** (`manager/situation_replay.py`: add a trigger, arms and a measure; see
     `manager/situation_press.py` for an example). Does the player do the job?
  2. **Whole matches** (copy `manager/press_noslide_check.py`: arms off / on, 128 seeds, every arm
     played; whole matches do not replay exactly, so never reuse old matches). Does it cost us?
     Report shots against, xG against, xG for, goal difference, freezes.
- Apply levers in a fresh match each time; if you wrap an env method per match, wrap the
  **original** once per process (a bug that cost us a night: wrappers stacked across matches).
- Matches at low priority (`nice -n 19`). Keep the laptop plugged in with the lid open (a closed
  lid on battery sleeps the machine and pauses the run).
- No Co-Authored-By / "Generated with" lines in commits. Don't edit `docs/DECISIONS.md`. Report
  results to Tejas (verdict first; 🟢 what worked, 🔴 what didn't, each 🔴 with its plan).

## Building the engine on a new machine

`ops/build_engine.sh` has Tejas's paths: change `P` (your conda env with Python 3.10 and Boost
Python) and `E` (your checkout's `upstream/third_party/gfootball_engine`). Linux needs the
upstream build dependencies (`upstream/README.md`: SDL2, Boost, cmake). After a build, copy
`libgame.dylib` / `libgame.so` into a pinned folder and point a shim at it
(see `docs/HANDOVER.md`, "Engine shims"), so rebuilding never changes a running test.

## Aniketh: counter runs, then overlapping full-back

**Counter runs** (`duty-counter`). Today a named runner (`set_runner`) only runs when the engine's
attacking-run trigger fires: `TeamAIController::Process`, the block under `// trigger attacking
runs` (`teamAIcontroller.cpp` ~line 224). It checks every 500 ms, only when we have settled
possession (`GetBestPossessionTeam() == team`), and rates distance and defender density. Real
counters run the moment the ball is won.
- New lever `set_counter(side, players, window_s)`: for `window_s` seconds after we win the ball
  in open play, each listed player sprints into the space behind their line at once (no 500 ms
  tick, no rating gate), toward the side away from the ball carrier.
- Situation: we win the ball in open play in our half. Arms: none vs counter on (both wingers +
  striker, 4 s). Measure: players behind their last defender within 4 s, our shots and xG within
  10 s. Pass mark (write it first): our xG within 10 s higher by more than 2.5 SE.
- Whole matches: does it leak (shots against) or cost possession?

**Overlapping full-back** (`duty-overlap`, after counter runs).
- New lever `set_overlap(side, full_back, winger)`: when that winger has the ball in their half on
  his side, the full-back sprints past him on the outside (target: level with or beyond the ball,
  near the touchline), then returns when the ball is lost.
- Situation: the winger receives in their half. Measure: full-back ahead of the ball within 3 s,
  passes to the full-back, crosses, xG within 10 s. Whole matches: shots against (the space he
  leaves behind).

**Position-offset test** (`lever-offset`; the lever exists, never tested). `set_position_offset(side,
player, attack=(dx, dy), defend=(dx, dy))` shifts a player's formation spot in metres, separately for
when we have the ball and when they do. Test it with full-back profiles (on one full-back):
stays home (att 0, def 0), inverted (att: 10 m in toward the middle), attacking (att: 15 m up),
and a striker dropping deep (att dx -15 m).
- Situation replay: we have settled possession in their half. Measure: the player's mean position
  over 10 s vs his normal spot (does he stand where he is told, within 3 m?), and touches.
  Pass mark (write it first): the mean position moves toward the offset by more than 2.5 SE, and
  ends within 3 m of the ordered spot.
- If he does not go there, find the engine rule pulling him back (as with marking: offside line,
  laziness, formation blend) and fix it; then whole matches (shots against for the attacking
  profile).

## Bernard: sweeper keeper for engine keepers

`ApplyKeeperRush` (`teamAIcontroller.cpp` ~line 1254) is only ever called from the human gamepad, so
the engine's own keeper never comes off his line for a ball in behind. Our trained keeper has a
Python sweeping rule (`manager/sweep.py` on the `ppo` branch: loose ball behind our outfield line
that the keeper can reach clearly before their nearest player -> sprint to it, clear long).
- New lever `set_sweeper(side, on, margin_s)`: the same rule inside the engine for an AI keeper,
  so any team (ours in tests, the opponent's styles) can have a sweeper keeper.
- Situation: a through ball or long ball lands behind our line (their striker running onto it).
  Arms: none vs sweeper. Measure: keeper reaches the ball first, their shot within 5 s, xG
  against. Pass mark (write it first): their shots within 5 s lower by more than 2.5 SE.
- Whole matches: goals against, chips/lobs over an advanced keeper (shots from > 25 m on goal).

## Tejas's machine (Claude, branch `attack-run`)

Only what needs this machine's running tests or every branch merged:
1. Press without the chaser slide (running: `runs/press_noslide`, replay check
   `runs/situations/press_noslide`).
2. Stepping-out fouls (count free kicks from stepping-out tackles, same replay).
3. Freeze rate on the current build (8-11 of 128 matches with no duties).
4. When Aniketh's and Bernard's branches report PASS: merge, re-run the inert check, then the
   style re-test on the full engine and the "how to beat each style" table (seeds 6000-6999).
