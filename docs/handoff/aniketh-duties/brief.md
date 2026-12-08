# Brief: overlapping full-back and position-offset test (for Aniketh)


Written 2026-12-08 on Tejas's machine, branch `attack-run`. You (and your Claude) have none of the
conversation behind this. Every file, function and command named here was checked to exist on
`origin/attack-run` when this was written. If something named here is missing, stop and ask Tejas;
do not substitute something that looks similar.

---

## 0. The job in one paragraph

Our manager AI picks tactics for a Google Research Football team whose players are run by the
game's own AI. To give the manager real playstyles we add **per-player duties** to the C++ game
engine ("this player marks that one", "this player makes the runs"). Two jobs are yours:
(A) **overlapping full-back**: build a new lever so a full-back runs past his winger on the outside
when the winger has the ball in their half; (B) **position-offset test**: a lever that already exists
(`set_position_offset`) has never been tested; test it with full-back profiles and fix the engine
if players do not go where they are told. For each: prove the player does the job (situation
replay, pass mark written first), then (for A) prove it does not cost us in whole matches.
**Done** = for each job, a committed `summary.md` with a verdict against a pass mark that was
committed before the run. **A clear FAIL with a diagnosis is a valid result**: several duties failed
first time here and the failure told us what to fix.

**Job 3 (added 2026-12-08):** the sweeper keeper lever, moved from Bernard. It has its own brief,
`brief_sweeper.md`, and plan, `plan_sweeper.md`; do it after the two jobs above.

## 1. Background you need (and only that)

**Project.** Patched Google Research Football (GRF), 11 v 11. The engine is C++ in
`upstream/third_party/gfootball_engine/`; Python bindings in its `ai.cpp`; Python wrappers in
`upstream/gfootball/env/football_env_core.py` (`FootballEnvCore`) and
`upstream/gfootball/env/football_env.py` (`FootballEnv`, the one you call as
`env.unwrapped.<call>("left"|"right", ...)`). Project rules: `CLAUDE.md` (repo root), `AGENTS.md`,
`docs/HANDOVER.md`, `docs/PARALLEL_PLAN.md`.

**How a duty is built (copy this pattern).** A duty is per-team state in `TeamAIController`
(`src/onthepitch/teamAIcontroller.hpp/.cpp`), keyed by `Player*`, set from Python by our
observation slot number (`ObservationOrder(team, ours)` maps slot -> `Player*`). Examples you can
read end to end:
- `SetRunnerOverride` (`set_runner`): teamAIcontroller.cpp, the block under
  `// trigger attacking runs` (about line 224) and `ApplyAttackingRun` (about line 1229).
- `SetCounter` / `CounterTarget` (`set_counter`): the closest example to an overlap run: a movement
  override at the end of `default_def.cpp`, `default_mid.cpp`, `default_off.cpp` (search
  `counter run`). It works (runners +6.3 ± 0.5 m further forward in 4 s,
  `runs/situations/counter`), but runners beyond the last defender drew more free kicks
  (+7.5 ± 1.9 points), probably offside: keep the overlapping full-back onside until the pass.
- `SetStepOut` / `StepsOut` and `SetPress` / `PressRank` / `PressActive` (about lines 1386-1470),
  used in `src/onthepitch/player/controller/elizacontroller.cpp` (search `PressRank`).
- `SetPositionOffset` (about line 1377) and where it is applied (about line 509, inside
  `GetAdaptedFormationPosition`).
- Bindings: `ai.cpp`, functions `set_press_python`, `set_step_out_python`, and the `.def(...)` list.

**Why the position-offset test is needed.** `set_position_offset(side, player, attack=(dx, dy),
defend=(dx, dy))` exists and is inert when unused, but nobody has checked a player actually stands
where told. When we tested man-marking, the engine pulled the marker back with three separate rules
(offside-line pull `ApplyOffsideTrap`, laziness `GetLazyVelocity`, a slow possession blend) and we
had to bypass each for ordered players (`src/onthepitch/strategies/offtheball/default_def.cpp`,
`default_mid.cpp`, `default_off.cpp`, search `ordered_marker`). Expect the same here.

**Frame and units.** Raw observation: x in [-1, 1] along the pitch, the left team (ours) defends
x = -1; y about [-0.42, 0.42]. Metres used in our checks: x * 52.5, y * 34 / 0.42
(`manager/situation_replay.py` `MX`, `manager/situation_press.py` `MY`). Inside the engine
everything is already in engine metres (`pitchHalfW = 55` in `src/gamedefines.hpp`); never apply the
52.5 scaling inside C++. `set_position_offset`: dx > 0 toward the opponent's goal, dy > 0 wider
(toward that player's own touchline); see the docstring in football_env_core.py line 474.

**Slots in our 11 v 11 scenario** (one observed run, `left_team_roles` in the raw observation, role
enum in `src/defines.hpp`: 0 GK, 1 CB, 2 LB, 3 RB, 4 DM, 5 CM, 6 LM, 7 RM, 8 AM, 9 CF):
slot 1 RM, 2 CF, 3 LB, 4 CB, 5 CB, 6 RB, 7-9 CM, 10 LM. Read `left_team_roles` yourself before
trusting this.

## 2. Exactly what to build

Set up first: `docs/PARALLEL_PLAN.md`, section "Building the engine on a new machine". Your seed
range is **7300-7999** (7001-7040 were used on Tejas's machine). Branch from `origin/attack-run`:
`duty-overlap`, then `lever-offset` (one branch per job, so each merges alone).

### A. Overlapping full-back (`duty-overlap`)

- `bool SetOverlap(int full_back, int winger)`: when that winger has the ball in the opponent's
  half, the full-back's target is beyond the ball on the outside (near the touchline), sprinting;
  when we lose the ball he returns to his normal duty. full_back = -1 clears.
- Python `set_overlap(side, full_back, winger)`.
- Situation: the winger receives the ball in their half. Arms: none vs overlap (LB slot 3 with LM
  slot 10; separately RB 6 with RM 1). Measures: full-back ahead of the ball within 3 s, passes to
  the full-back, crosses, our xG in 10 s. Seeds 7301-7340. Whole matches: seeds 7401-7528.

### B. Position-offset test (`lever-offset`)

No new lever. Profiles on one full-back (LB slot 3), all `set_position_offset`:
stays home `attack=(0, 0)`; attacking `attack=(15, 0)`; inverted `attack=(5, -10)` (dy < 0 =
narrower); plus striker deep, CF slot 2 `attack=(-15, 0)`.
- Situation: we have settled possession in their half (team 0 owns, ball x > 0, held 2 s).
  Measure: the player's mean position over 10 s minus his position with no offset (same snapshot),
  in metres, and his distance to the ordered spot. Seeds 7601-7640.
- If he does not go there: trace one situation step by step (positions and
  `env.unwrapped.get_last_commands("left")`), find the engine rule pulling him back, bypass it for
  players with an offset (as `ordered_marker` does), rebuild, re-test on new seeds.

## 3. Oversights to look for

### 3.1 Wrappers stacking across matches (happened here, cost a night)
A whole-match script that wraps `AIManagerEnv._apply` **inside** each match wrapped the previous
match's wrapper in the same worker process, so after a few matches every arm (even "off") had
every duty. Numbers looked normal; "both - off" came out exactly 0.000.
Check: wrap the original once per process (`manager/press_noslide_check.py` does:
`_apply_upstream`), and after any whole-match run count how many seeds each arm differs from off
on xG; it must be most of them (here: 119-124 of 128).

### 3.2 Whole matches do not replay exactly (happened)
The same seed, engine and arm gave a different xG for (1.54 vs 0.00) in a re-play. Never reuse
matches from an earlier run as an arm. Situation replay *is* exact (snapshot -> `set_state`);
whole matches are not.

### 3.3 The tool prints its own verdict, not your pass mark (happened twice)
`manager/situation_replay.py` writes "PASS 🟢" if *any* primary measure moves by more than 2.5 SE;
`manager/stall_check.py` prints its own stall rule. Your pass mark may differ (direction, two
conditions). Check: read your `PREREGISTERED.md` and judge by it; if the header disagrees, write the
correct verdict into `summary.md` by hand and say so in the commit message.

### 3.4 The engine's possession estimate disables actions (happened)
`teamHasBestPossession` / `GetBestPossessionTeam()` is a time-to-ball estimate, not who has the
ball. It flips early, and code gated by it silently never runs (our stepping-out tackles never
fired until we switched to actual possession: `HasPossession()`, `GetDesignatedTeamPossessionPlayer()`).
Check: in the smoke test, log that your duty branch actually runs (count steps where the listed
player has the run target) before any measured run.

### 3.5 Moving the player does nothing if the movement ignores direction (happened)
With `forceMagnet` on, the engine's movement goes to the ball regardless of the direction you set.
Check: a smoke replay printing the player's position every 0.8 s with and without the duty.

### 3.6 Measures that count the wrong moments (happened twice)
Marking v1 averaged from the moment of the trigger, when the marker was still 25 m away; v2 kept
measuring after a restart and after a goal (kick-off positions gave 25.8 m "failures"). Check: stop
measuring at the first `game_mode != 0`, and start only when the player could have arrived.

### 3.7 Triggers that fire at the wrong instant (happened)
"The carrier has the ball" fired as he released it. Require the condition to hold for 5 steps
(0.5 s); see `step_trigger` in `manager/situation_press.py`.

### 3.8 Duties that foul (happened)
Our pressing players were given a committed sliding tackle; 26% of press moments then ended in a
free kick (4% without), and the press cost us xG. Any duty that sprints near the ball can do this.
Check: count restarts (`game_mode` 3 = free kick) per arm in the situation replay.

### 3.9 Stale or wrong engine
`PYTHONPATH=<shim>:upstream:.` with the shim first; without it the older installed gfootball is used
with no warning. Rebuilding while a test runs changes the engine under it: copy the built library to
a pinned folder and point the shim there (`docs/HANDOVER.md`, "Engine shims"). Check:
`python -c "import gfootball_engine; print(gfootball_engine.__file__)"` with your PYTHONPATH
must print a path inside your shim folder (not `realpath`: the shim's files are links).

### 3.10 Inert means identical, on your machine
Traces differ across machines and builds. Make the reference on your machine from `attack-run`
*before* your change (`python -m manager.marking_check --inert-trace ref.npz`), then with your
change and the lever unused (`--inert-trace new.npz`), then `--compare ref.npz new.npz` must print
`INERT: identical`.

### 3.11 Levers are not in the saved state
`get_state` / `set_state` do not save duties. The replay tool clears and re-applies levers for every
arm (`_clear`, `_base` in `manager/situation_replay.py`). Your situation module must extend
`_clear` to remove your lever, or the previous arm's duty leaks into the next.

### 3.12 SE over the wrong unit
Situations from one match are not independent. The tool averages per match first, then takes
mean ± SE over matches. Whole matches: paired by seed, mean ± SE over seeds. Never SE over steps.
8 seeds is too few (one 8-seed +0.75 here was luck); an early +0.44 at 52 seeds shrank to +0.09
at 128.

### 3.13 Changing the plan after seeing data
Write `PREREGISTERED.md`, then `shasum -a 256 <it> <scripts> > frozen.sha256`, commit, then run.
A fix found before any counted match goes in as a dated addendum, re-frozen. After counted matches:
a new version (v2) with new seeds.

### 3.14 Difficulty and environment
Both teams' difficulty must be set: `left_team_difficulty` and `right_team_difficulty` 0.95
(`manager/situation_replay.py` `_env` and `manager/ai_env.py` do it; the defaults are 1.0 v 0.6).
Our base shape in every test: `STYLES["compact"]` (`manager/style_counter.py`), set by `_base`.

### 3.15 Files and rules not yours
Don't edit `docs/DECISIONS.md`, other roles' folders (`docs/roles/*.md`), or other people's
team-log entries. Don't commit large data or `.pt` files. No `Co-Authored-By` or "Generated with"
lines in commits. Keep the machine plugged in with the lid open (a closed lid on battery slept
Tejas's machine and stalled a run for 3 hours).

## 4. Pass marks (proposals: Tejas's call; write the final ones into PREREGISTERED.md first)

- Overlap, situation: full-back ahead of the ball within 3 s, higher by more than 2.5 SE; whole
  matches: shots against not higher by more than 2 SE.
- Offset, situation: per profile, the player's mean position moves toward the ordered spot by more
  than 2.5 SE **and** ends within 3 m of it. The stays-home profile (offset 0) is the control: it
  must show no move (within 2 SE); if it moves, the measure is broken.
- Every run reports restarts (free kicks) per arm, with no pass mark.

PASS means the duty goes into styles; FAIL means trace, fix, re-test as v2 on new seeds.

## 5. How to report back

Per duty, in its run folder: `PREREGISTERED.md`, `frozen.sha256`, `summary.md`, the jsonl.
Commit them with `git add -f` (`runs/` is git-ignored; small text files only), push your branch,
and send Tejas: verdict first against the pass mark; 🟢 what worked, 🔴 what did not, each 🔴 with
"planned: yes / needs a plan" and the plan; mean ± SE and n for every number.
Log your own entries in the team log as `CLAUDE.md` describes.

## 6. What happens with the work afterwards

Tejas's machine merges your branches into `attack-run`, re-runs the inert check, then uses your
levers in the style re-test and the "how to beat each style" table. So the **Python signatures**
(`set_overlap(side, full_back, winger)`) and "off by default,
inert when off" must not drift. Keep your C++ changes inside new functions and short, clearly
marked (`// rl_project (date): ...`) additions so the merge with other branches stays clean.


## Status update 2026-12-08 (read before this brief; it overrides older slot numbers)

- Real slots (`manager/slots.py`, both teams): 0 GK, 1 full-back A, 2 CB A, 3 CB B, 4 full-back B,
  5 mid A, 6 holding mid, 7 mid B, 8 winger A, 9 striker, 10 winger B. Overlap pairs 8→1, 10→4.
  The scenario role labels do not match these (slot 2 is labelled CF, 9 CM, 5 CB); the engine read
  routines from the labels. `set_position_roles(side, True)` (attack-run a9bda37) fixes it and is
  being tested in whole matches (`runs/roles_matches/`); if it passes, every arm must switch it on.
- Current state of every lever and the reporting / no-hallucination rules: `docs/HANDOVER.md`.
