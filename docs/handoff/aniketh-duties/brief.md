# Brief: three player duties in the football engine (for Aniketh)

> **Update 2026-12-08 11:40: counter runs (section A, plan phase 2) were built on Tejas's machine**
> (`set_counter(side, player, window_s)` on `attack-run`, inert check passed; situation check running
> there, `runs/situations/counter`). **Skip them.** Your jobs: (B) overlapping full-back and (C) the
> position-offset test. Counter runs stay on Tejas's machine.


Written 2026-12-08 on Tejas's machine, branch `attack-run`. You (and your Claude) have none of the
conversation behind this. Every file, function and command named here was checked to exist on
`origin/attack-run` when this was written. If something named here is missing, stop and ask Tejas;
do not substitute something that looks similar.

---

## 0. The job in one paragraph

Our manager AI picks tactics for a Google Research Football team whose players are run by the
game's own AI. To give the manager real playstyles we add **per-player duties** to the C++ game
engine ("this player marks that one", "this player makes the runs"). Three duties are yours:
(A) **counter runs**: listed players sprint in behind the moment we win the ball;
(B) **overlapping full-back**: a full-back runs past his winger on the outside when the winger has
the ball in their half; (C) **position-offset test**: a lever that already exists
(`set_position_offset`) has never been tested; test it with full-back profiles and fix the engine
if players do not go where they are told. For each: build (A, B), prove the player does the job
(situation replay, pass mark written first), then prove it does not cost us in whole matches.
**Done** = for each duty, a committed `summary.md` with a verdict against a pass mark that was
committed before the run. **A clear FAIL with a diagnosis is a valid result**: several duties failed
first time here and the failure told us what to fix.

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
- `SetStepOut` / `StepsOut` and `SetPress` / `PressRank` / `PressActive` (about lines 1386-1470),
  used in `src/onthepitch/player/controller/elizacontroller.cpp` (search `PressRank`).
- `SetPositionOffset` (about line 1377) and where it is applied (about line 509, inside
  `GetAdaptedFormationPosition`).
- Bindings: `ai.cpp`, functions `set_press_python`, `set_step_out_python`, and the `.def(...)` list.

**Why counter runs are needed (measured).** The named runner works: `runs/attack_run/summary.md`
(29 pairs): left winger (slot 10) level with or beyond their last defender 5.7% -> 18.1% of our
possession (+0.124 ± 0.028), xG for +0.26 ± 0.14 per match. But the engine only starts a run every
500 ms, only when it thinks we have *settled* possession (`match->GetBestPossessionTeam() == team`,
teamAIcontroller.cpp about line 231), and only if a distance and defender-density rating passes.
So nobody runs in the first seconds after a turnover, the best moment for a counter.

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
range is **7000-7999** (nobody else uses it). Branch from `origin/attack-run`:
`duty-counter`, then `duty-overlap`, `lever-offset` (one branch per duty, so each merges alone).

### A. Counter runs (`duty-counter`)

C++ (`TeamAIController`):
- `bool SetCounter(int player, float window_s)`: player = our slot; window_s <= 0 removes him;
  player = -1 clears all. Store `std::map<Player*, float> counterWindow`.
- Detect "we just won the ball in open play" from **actual** possession (`team->HasPossession()`
  this step and not the previous step, `match->IsInPlay()`, not `match->IsInSetPiece()`), and
  record the time. Do **not** gate on `GetBestPossessionTeam()` (see oversight 3.4).
- For `window_s` after that moment, a listed player gets a run target in behind their last
  defender, on the side away from the ball carrier, and sprints (the runner's movement is read in
  `src/onthepitch/player/controller/strategies/offtheball/default_mid.cpp` about line 53, via
  `GetAttackingRunPlayer()`; `match.cpp` about line 926 exposes it in the observation).
- Python: `FootballEnvCore.set_counter(left_team, player, window_s)` and
  `FootballEnv.set_counter(side, player, window_s)`, same style as `set_step_out`.

Test 1, situation replay (`manager/situation_counter.py`, registering into
`manager.situation_replay.SITUATIONS` like `manager/situation_press.py` does):
- trigger: we win the ball in open play in our half (team 0 owns the ball, did not the step
  before, `game_mode` 0, ball x < 0); arms: none vs counter (slots 1, 2, 10, window 4 s);
  `_clear` must also call `set_counter("left", -1, 0)`.
- measures over 10 s: players level with or beyond their last defender at 4 s; our shots; our xG
  (the project's xG table: `AIManagerEnv` loads it as `self.xg = Table.load(XG_TABLE)` in
  `manager/ai_env.py` and scores a shot with `self.xg(x_m, y_m)` in `_track`; or count shots and
  say so); ball lost within 10 s.
- run: `PYTHONPATH=<your shim>:upstream:. nice -n 19 python -m manager.situation_counter
  counter --seeds 7001-7040 --jobs 4`. Output `runs/situations/counter/` (`situations.jsonl`,
  `summary.md`); it resumes from the jsonl.

Test 2, whole matches (`manager/counter_check.py`, a copy of `manager/press_noslide_check.py`):
arms off / counter, seeds 7101-7228, every arm played. Output `runs/counter/`.

### B. Overlapping full-back (`duty-overlap`)

- `bool SetOverlap(int full_back, int winger)`: when that winger has the ball in the opponent's
  half, the full-back's target is beyond the ball on the outside (near the touchline), sprinting;
  when we lose the ball he returns to his normal duty. full_back = -1 clears.
- Python `set_overlap(side, full_back, winger)`.
- Situation: the winger receives the ball in their half. Arms: none vs overlap (LB slot 3 with LM
  slot 10; separately RB 6 with RM 1). Measures: full-back ahead of the ball within 3 s, passes to
  the full-back, crosses, our xG in 10 s. Seeds 7301-7340. Whole matches: seeds 7401-7528.

### C. Position-offset test (`lever-offset`)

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

- Counter, situation: our xG within 10 s, counter - none, higher by more than 2.5 SE. Control:
  players level with their last defender at 4 s must rise (if it does not, the duty never ran).
- Counter, whole matches: shots against, counter - off, not higher by more than 2 SE.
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
(`set_counter(side, player, window_s)`, `set_overlap(side, full_back, winger)`) and "off by default,
inert when off" must not drift. Keep your C++ changes inside new functions and short, clearly
marked (`// rl_project (date): ...`) additions so the merge with other branches stays clean.
