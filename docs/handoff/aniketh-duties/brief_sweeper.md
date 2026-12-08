# Brief: sweeper keeper for the engine's own keepers (for Aniketh, job 3)

Written 2026-12-08 on Tejas's machine, branch `attack-run`. You (and your Claude) have none of the
conversation behind this. Every file, function and command named here was checked to exist when
this was written (on `origin/attack-run`, or `origin/ppo` where marked). If something is missing,
stop and ask Tejas; do not substitute something that looks similar.

---

## 0. The job in one paragraph

The game's own AI keeper never comes off his line for a ball played in behind the defence: the
rush-out code exists, but only a human's gamepad button ever triggers it. Our trained keeper has a
Python sweeping rule that does this. Your job: put that rule **inside the C++ engine** as a lever,
`set_sweeper(side, on, margin_s)`, so any engine-run keeper (ours in tests, the opponent's in
style tests) can be a sweeper keeper. Then prove the keeper does the job (situation replay, pass
mark written first) and that it does not cost goals in whole matches (lobs over an advanced
keeper). **Done** = a committed `summary.md` for each check with a verdict against a pass mark
committed before the run. **A clear FAIL with a diagnosis is a valid result.**

## 1. Background you need (and only that)

**Project.** Patched Google Research Football (GRF), 11 v 11. Engine C++ in
`upstream/third_party/gfootball_engine/`; Python bindings in its `ai.cpp`; Python wrappers in
`upstream/gfootball/env/football_env_core.py` (`FootballEnvCore`) and
`upstream/gfootball/env/football_env.py` (`FootballEnv`, called as
`env.unwrapped.<call>("left"|"right", ...)`). Rules: `CLAUDE.md`, `AGENTS.md`, `docs/HANDOVER.md`,
`docs/PARALLEL_PLAN.md`, your own `docs/roles/goalkeeper.md`.

**Where the keeper rush lives (read these).**
- `TeamAIController::ApplyKeeperRush()` (`src/onthepitch/teamAIcontroller.cpp`, about line 1254)
  sets `endApplyKeeperRush_ms = now + 300`.
- `src/onthepitch/player/controller/strategies/offtheball/goalie_default.cpp`, about line 162:
  `applyRushOut = GetEndApplyKeeperRush_ms() > now`, and if so `awayFromGoalBias = 1.0f` (the keeper
  moves out along the ball-to-goal line).
- The only caller: `src/onthepitch/player/controller/humancontroller.cpp`, about line 291
  (`e_ButtonFunction_KeeperRush`), i.e. a human button. So an AI keeper never rushes.

**The Python rule to port** (on branch `ppo`, not `attack-run`):
`git show origin/ppo:manager/sweep.py`. `sweep_target(raw)`: when the ball is loose
(`ball_owned_team == -1`), below 2 m (`HIGH_M`), predict its path for 2.5 s (`HORIZON_S`, rolling
slowdown 0.97 per 0.1 s step); for each point that is behind our deepest outfield player and within
35 m of our goal line (`MAX_OUT_M`), the keeper goes if he gets there (0.3 s start-up `START_S` +
distance / 8 m/s `SPRINT`) at least 0.3 s (`MARGIN_S`) before their nearest player.
Measured (`git show origin/ppo:runs/sweep/summary.md`, keeper v3 under the rule, seeds 8001-8032,
32 paired matches per style): with our compact style goal difference +0.12 ± 0.12, sweeps per match
0.84 ± 0.16; with the default style +0.44 ± 0.22. So the rule fires and is not harmful there.

**Frames: three different ones in this project (a real trap, see 3.3).**
- `manager/sweep.py`: metres = raw * (54.4, -83.6), **y flipped**, our goal line x = -54.4.
- Our checks (`manager/situation_replay.py`): metres = raw x * 52.5, raw y * 34 / 0.42.
- Inside the engine: engine metres already, `pitchHalfW = 55` (`src/gamedefines.hpp`); our goal is
  at x = `pitchHalfW * team->GetDynamicSide()` (see `TeamAIController::PressActive`).
Port the *rule* (times, margins, distances in metres), not the Python scaling.

## 2. Exactly what to build

Set up first: `docs/PARALLEL_PLAN.md`, "Building the engine on a new machine". Your seed range is
**8101-8999** (8001-8032 were used by the sweep test on `ppo`; do not reuse them). Branch from
`origin/attack-run`: `duty-sweeper`.

C++ (`TeamAIController`):
- `bool SetSweeper(bool on, float margin_s)` and state `bool sweeperOn = false; float sweeperMargin = 0.3f;`.
- In `TeamAIController::Process` (where the attacking-run trigger is, about line 224), every step:
  if `sweeperOn`, and the ball is loose and low, and the predicted ball path enters the space behind
  our deepest outfield player within 35 m of our goal line, and our keeper (`team->GetGoalie()`)
  wins the race to that point by `sweeperMargin` -> `ApplyKeeperRush()`.
- Python: `FootballEnvCore.set_sweeper(left_team, on, margin_s=0.3)` and
  `FootballEnv.set_sweeper(side, on, margin_s=0.3)`; binding `set_sweeper_python` in `ai.cpp`, same
  style as `set_step_out_python`.

Test 1, situation replay (`manager/situation_sweeper.py`, registering into
`manager.situation_replay.SITUATIONS` like `manager/situation_press.py`):
- Use `manager/situation_replay.py`'s `_env(seed)`: **every** player, both keepers included, is
  the game AI there (`number_of_left_players_agent_controls=0`), which is what you need.
- trigger: their pass (ball loose, last owner team 1) whose path goes behind our deepest outfield
  player, within 35 m of our goal. Hold-type triggers fire at the wrong instant (3.6).
- arms: none vs `set_sweeper("left", True, 0.3)`; `_clear` must also call
  `set_sweeper("left", False)`.
- measures over 5 s: keeper first to the ball; their shot within 5 s; their xG within 5 s; goals.
- run: `PYTHONPATH=<your shim>:upstream:. nice -n 19 python -m manager.situation_sweeper sweeper
  --seeds 8101-8140 --jobs 4`. Output `runs/situations/sweeper/`; resumes from its jsonl.

Test 2, whole matches with the engine keeper (not keeper v3, see 3.1): a copy of
`manager/press_noslide_check.py` driving `manager/situation_replay.py`'s all-AI environment for a
full match, arms off / sweeper, seeds 8201-8328, every arm played. Report goals against, shots
against, shots from more than 25 m (lobs), freezes.

## 3. Oversights to look for

### 3.1 Our whole-match env does not use the engine keeper
`manager/ai_env.py` `AIManagerEnv` creates `OutfieldEnv(..., keeper="agent", ai_slots=range(1, 11))`:
our keeper there is the trained keeper v3, controlled from Python, so an engine lever on **our**
keeper does nothing in those matches. Numbers would come out as "no effect" with no error.
Check: in a smoke match, count `ApplyKeeperRush` calls (a temporary counter you print) for the side
you test; it must be > 0. Use the all-AI env, or put the lever on the opponent (`"right"`).

### 3.2 The rush-out lasts 300 ms
`ApplyKeeperRush` sets `now + 300`. If you call it once, the keeper takes three steps and goes
back. Re-apply it every step while the rule holds. Check: keeper position every 0.1 s in a smoke
replay: he must keep going until he reaches the ball or the rule stops.

### 3.3 Three frames, one flipped (see section 1)
Porting the Python constants with its 54.4 / -83.6 scaling into C++ (which is already in metres,
55 half-length) puts the "behind the line" test in the wrong place, quietly. Check: in a smoke
replay, print the engine's predicted interception point and the ball's later actual position; they
must agree within about 2 m.

### 3.4 Wrappers stacking across matches (happened here, cost a night)
A whole-match script that wraps an env method inside each match wraps the previous match's wrapper
in the same worker; every arm ends up with every lever. Wrap the original once per process
(`_apply_upstream` in `manager/press_noslide_check.py`) and count how many seeds each arm differs
from off; it must be most of them.

### 3.5 Whole matches do not replay exactly (happened)
Same seed and arm gave a different xG on a re-play. Never reuse old matches as an arm. Situation
replay is exact; whole matches are not.

### 3.6 Triggers and measures counting the wrong moments (happened)
A trigger fired as the carrier released the ball; a measure kept counting after a restart and a
goal. Stop measuring at the first `game_mode != 0`; check the trigger on 5 printed situations by eye
before the run.

### 3.7 The tool's printed verdict is not your pass mark (happened twice)
`manager/situation_replay.py` prints "PASS" if any primary measure moves by more than 2.5 SE, in
either direction. Judge by your `PREREGISTERED.md`; correct `summary.md` by hand if they disagree.

### 3.8 Stale engine, inert check on your machine
Shim first on `PYTHONPATH`, pinned library copy (`docs/HANDOVER.md`, "Engine shims");
`python -c "import gfootball_engine; print(gfootball_engine.__file__)"` must print a path in your shim. Inert check:
reference trace from `attack-run` before your change, then with it (lever unused),
`python -m manager.marking_check --compare ref.npz new.npz` -> `INERT: identical`.

### 3.9 SE and seeds
Per match first, then mean ± SE over matches (situations from one match are not independent).
Goals against per match are rare events: at 128 matches the SE on goals against was about 0.07;
expect a real but small effect to need all 128.

### 3.10 Rules
Both difficulties 0.95 (set in `_env`); our shape `STYLES["compact"]` (`_base`). Pass mark written,
frozen (`shasum -a 256`) and committed before any counted match. Don't edit `docs/DECISIONS.md` or
other roles' folders; no `Co-Authored-By` / "Generated with" lines; machine plugged in, lid open.

## 4. Pass marks (proposals: Tejas's call, and yours as keeper owner; final ones go in PREREGISTERED.md first)

- Situation: their shots within 5 s, sweeper - none, lower by more than 2.5 SE. Control: keeper
  first to the ball must rise (if it does not, the lever never fired).
- Whole matches: goals against, sweeper - off, not higher by more than 2 SE, and shots from more
  than 25 m reported (the lob risk).

PASS -> the lever goes into styles (both for us and for opponents). FAIL -> trace, fix, v2 on new
seeds.

## 5. How to report back

Run folders with `PREREGISTERED.md`, `frozen.sha256`, `summary.md`, jsonl; commit with `git add -f`
(`runs/` is ignored; small text files only); push `duty-sweeper`; send Tejas the verdict first,
🟢 / 🔴 with plans, mean ± SE and n. Your own team-log entries as `CLAUDE.md` describes.

## 6. What happens with the work afterwards

Tejas's machine merges `duty-sweeper` into `attack-run`, re-runs the inert check, and uses
`set_sweeper(side, on, margin_s)` in the style tests (including giving opponents a sweeper keeper).
The Python signature and "off by default, inert when off" must not drift. Keep the C++ change in new
functions plus one call in `Process`, marked `// rl_project (date): ...`.


## Status update 2026-12-08 (read before this brief; it overrides older slot numbers)

- Real slots (`manager/slots.py`, both teams): 0 GK, 1 full-back A, 2 CB A, 3 CB B, 4 full-back B,
  5 mid A, 6 holding mid, 7 mid B, 8 winger A, 9 striker, 10 winger B. Overlap pairs 8→1, 10→4.
  The scenario role labels do not match these (slot 2 is labelled CF, 9 CM, 5 CB); the engine read
  routines from the labels. `set_position_roles(side, True)` (attack-run a9bda37) fixes it and is
  being tested in whole matches (`runs/roles_matches/`); if it passes, every arm must switch it on.
- Current state of every lever and the reporting / no-hallucination rules: `docs/HANDOVER.md`.
