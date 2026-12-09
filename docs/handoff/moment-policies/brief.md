# Brief: moment policies for the manager's playstyles (Rolando, to split with Rodrigo), 2026-12-08

Written for a reader (and their Claude) with none of the conversation behind it. Every file, function,
command and number below was checked against branch `attack-run` at commit 65d1528 (or `mappo-of` where
it says so). Numbers carry their source. Anything marked **proposal** is Tejas's call, not decided.

---

## 0. The job in one paragraph

The team stays the game's hard AI. The manager picks one of three playstyles (gegenpress, low block +
counter, default), each built from engine levers. Engine levers have hit two walls that a small RL
policy could get past: (1) our pressers reach the carrier but do not win the ball, and (2) set pieces
are left to the engine. The job is to build **moment policies**: a small policy that takes control of
a few of our players for a few seconds at a clearly defined moment (a trigger), does better than the
AI there, and hands the players back. Four pieces: **A** the mid-match handover AI ↔ policy (the
blocker, nothing else can run in a match without it); **B** a counter-press "hunter" policy; **C** a
test of Rolando's existing `Aggressive_MF` as low block's counter carrier; **D** set-piece policies
(free kicks, corners, penalty taker) with one fixed taker. Done = each policy beats the engine version
on a pre-registered, frozen test, with the no-harm checks not worse. **A clear negative result is a
valid outcome** ("the policy does not beat the engine here, because ...") and is reported the same way.

Rolando owns the whole job and decides who does what. A suggested split is in §2.0.

---

## 1. Background you need (and only that)

### 1.1 The project in a few lines
- Patched Google Research Football (GRF), 11 v 11. Engine C++ in `upstream/third_party/gfootball_engine/`,
  Python env in `upstream/gfootball/env/`. Always run with `PYTHONPATH=upstream:.` (or a pinned engine
  folder first, see §3.4): an older gfootball may be installed and would be used without warning.
- Engine AI difficulty: always set **both** `left_team_difficulty` and `right_team_difficulty` to 0.95
  for 11 v 11 (defaults are unequal: left 1.0, right 0.6, and difficulty scales every player's stats).
- Our side is **left**, slots in observation order. Where each slot really plays (`manager/slots.py`; the
  scenario's role labels are wrong, never use them): 0 GK, 1 full-back A, 2 CB A, 3 CB B, 4 full-back B,
  5 mid A, 6 holding mid, 7 mid B, 8 winger A, 9 striker, 10 winger B.
- The demo opponent is **one human** who controls their ball carrier; his other players keep the
  engine's default shape. So opponents differ in **on-ball habits** only.

### 1.2 What the manager has now (why policies, not more levers)
- **Gegenpress** passed its frozen test (`runs/gegenpress_test/summary.md`, 40 seeds, vs default):
  back line +8.0 ± 1.2 m, regains in their half +7.7 ± 1.1 per match, team −3.5 ± 0.4 m shorter,
  xG against −0.38 ± 0.12. Against habit opponents it beats default by +0.91 ± 0.21 (short passer)
  and +0.78 ± 0.17 (long ball) in xG difference.
- **Low block + counter** (`runs/low_block_test/summary.md`, 40 seeds vs default): xG against
  −0.60 ± 0.11, goal difference +0.83 ± 0.21.
- **Wall 1, pressing:** "won back within 10 s" (share of their regains we win back within 10 s) moved
  +0.015 ± 0.018 in the frozen gegenpress run and was flat in all 6 engine press settings tried
  (`runs/high_line_screen`). The pressers arrive; the engine's own tackle decision does not go in.
  **Hypothesis**, not proven: the limit is the engine's tackle decision.
- **Wall 2, low block's counter:** after a regain in our half, the attack reaches the final third
  after ~10% of regains (match traces in `runs/low_block_screen/npz`, shares, no SE). Holding the front
  three 15 m up restored xG for, but the final-third share did not move.
- **Set pieces** per match, both teams, 472 full matches (`runs/gegenpress_test/npz` +
  `runs/low_block_screen/npz`): free kick 4.2, goal kick 2.1, throw-in 0.6, corner 0.19,
  penalty 0.04. How many free kicks are in their half, and our xG from them now, is **not measured yet**
  (step D1 does it).

### 1.3 What already exists that you will use
- **Contract** (proposal, on `attack-run`): `docs/policies/CONTRACT.md`, `manager/policy_contract.py`
  (`MomentPolicy` protocol with `act(obs, slots, shadow) -> dict`, `check_actions`, reference policy
  `FollowAI`), `tests/test_policy_contract.py` (3 pass, 1 **strict xfail** `test_mid_match_handover`
  until piece A exists).
- **Env wrapper** `outfield/env/env.py`: `OutfieldEnv(scenario, seed, *, keeper=..., sampler=...,
  config=..., ai_slots=())`. `obs["actor"]` float32[11, 960]; `obs["masks"]` per head
  (`outfield/env/actions.py`: `HEADS = {"move": 17, "speed": 3, "ball": 8, "defend": 5}`; ball head
  includes `through_ball`). `ai_slots` hands outfield slots to the game AI **but only at construction**.
- **Shadow AI** `FootballEnvCore.get_shadow_commands(left_team)` (`upstream/gfootball/env/football_env_core.py`):
  what the AI would have chosen for each player, columns `SHADOW_COLUMNS = ('function_type',
  'use_movement', 'dir_x', 'dir_y', 'velocity', 'n_choices', 'external', 'checks', 'agree')`; needs env
  config `shadow_commands: 1`.
- **Situation replay** `manager/situation_replay.py`: harvests engine snapshots at a trigger
  (`u.get_state()`) and replays every arm from the same snapshot (`u.set_state(snap)`); replay is exact,
  so arms are paired per situation; mean ± SE is per match (situations from one match are not
  independent). Today it runs the raw env with every player on the AI; it has **never been used with
  `OutfieldEnv` or with a policy in control** (see §3.3).
- **Measures**: `manager.high_line_check.press_measures(d)` → `won_back_10s`, `regains_their_half`
  from a saved match trace; `manager.probe_report.side_metrics(d, side)` for everything else; xG from
  `value/xg_table.json` via `value.xg.Table` (see `manager/habit_check.py` `_run` for the exact use).
- **Whole-match runner**: `manager/engine_styles.py` `play(name, seed, out_dir)`, used with a
  monkeypatched `OutfieldEnv.reset` that calls setters on `self._env.unwrapped`. Working examples:
  `manager/gegenpress_test.py`, `manager/low_block_test.py` (both styles' setter calls are there).
- **Habit opponents** (engine on-ball styles, `set_on_ball_style("right", p, name)` for p in 1..10):
  `short_passer`, `long_baller`, `dribbler`, `quick_counter` show their signature; `crosser` and
  `through_ball` **do not yet** (v1 screen, `runs/habit_check/summary.md`, 24 seeds, vs no habit):
  dribbler carry per possession +11.7 ± 1.2 m, passes per possession −0.22 ± 0.04; quick counter
  forward share after a regain +0.131 ± 0.043; crosser crosses −0.25 ± 0.31; through ball passes behind
  the line +0.04 ± 0.52. Tejas is fixing crosser and through ball; train on the four that work until then.
- **Rolando's checkpoints** (branch `mappo-of`): `checkpoints/Aggressive_MF` (from the
  `Midfielder_Policy` preset: 4 v 4 from the middle third; greedy, 200 games: reaches the final third in
  90% of games, 4.4 s on average, 79–100% from every start depth; 92% / 84% / 84% at rival difficulty
  0.05 / 0.5 / 0.95, 100 games each; **dribbles only**: its ball head collapsed to "none", 0 passes,
  no shots; source `outfield/checkpoint_log.md` on `mappo-of`), `checkpoints/Midfielder_Policy`,
  `checkpoints/midfield_in_training`; Rodrigo's `checkpoints/messi` and `checkpoints/assist`
  (branch `rodrigo-2v0-pases`). Trainer: `mappo/` (`python -m mappo.run --preset ...`).
- **Set-piece taker**: chosen in `TeamAIController::PrepareSetPiece` (`teamAIcontroller.cpp`) as the
  player closest to the ball (`AI_GetClosestPlayers(..., 2)`, `taker = players[0]`). There is no lever
  to fix the taker yet (piece D adds one). GRF has a corner scenario `upstream/gfootball/scenarios/academy_corner.py`.

---

## 2. Exactly what to build

### 2.0 Who does what (suggested; Rolando decides)
- **Rolando:** A (handover), B (hunters), C (Aggressive_MF test). A first; B and C need it.
- **Rodrigo:** D (set pieces): D1 measurement and D2 taker lever can start at once; D3+ need A.

### 2.1 Branch and setup
- Make **one** branch for this job from `attack-run`: `moment-policies`. Merge `origin/mappo-of` into it
  (the trainer and checkpoints live there). **This merge conflicts** in `outfield/env/env.py` and
  `outfield/env/actions.py` (checked with `git merge-tree`, 2026-12-08). `attack-run` added `ai_slots`
  and per-game reseeding; `mappo-of` added drills and rewards. Keep both; heads and `OBS_SIZE` are the
  same on both sides (checked), so the conflicts are additive. Pass check after the merge:
  `PYTHONPATH=upstream:. python -m pytest tests/test_policy_contract.py tests/test_env_ai_slots.py -q`
  → contract 3 passed 1 xfailed, ai_slots tests pass; and the `mappo` tests you already run.
- Build the engine on your own machine after every pull that touches `upstream/third_party/`
  (`./build.sh`). Compare arms only on one machine (Linux and macOS builds give different matches).
- Seeds (**proposal**): Rolando 14001–14999, Rodrigo 13001–13999. Never reuse a seed between a
  screen and the counted run.

### 2.2 Piece A: mid-match handover (blocker)
- **Where:** `outfield/env/env.py` (and `outfield/env/actions.py` `Adapter`, which holds `ai_slots`).
- **Interface (pinned, the contract test checks it):** `OutfieldEnv.set_policy_slots(slots: Iterable[int])`
  — from the next `step`, exactly these outfield slots (1–10) take actions from the caller; every other
  outfield slot is played by the game AI (as `ai_slots` does now). `set_policy_slots(())` hands all back.
  Callable any number of times inside a game. Keeper unchanged.
- **Behaviour to prove:** (1) with `set_policy_slots(())` every step, a match is identical to the pure
  AI (inert check, §3.1); (2) after a handback, the AI plays that slot normally within 1 s (check: the
  shadow command's `agree` / the AI's `function_type` resume; and the player moves, not frozen);
  (3) switching every 2 s for a whole match does not crash or stall.
- **Then:** remove the `xfail` from `tests/test_policy_contract.py::test_mid_match_handover` and make it
  a real test of (1)–(3) on a short game.
- **Also needed:** a policy runner: `manager/policy_runner.py` (new) with
  `run_match(policy, trigger, seed, ours_setup, theirs_setup, out_dir)` that plays a whole 11 v 11 match,
  calls `trigger(obs, raw)` every step, hands the returned slots to the policy for its window, calls
  `check_actions` on every output, and saves the same trace format as `manager/engine_styles.play` so
  every existing measure works unchanged.

### 2.3 Piece B: counter-press hunter policy
- **Trigger** (open play only, `game_mode == 0`): the opponent wins the ball from us (owner team goes
  0 → 1). **Slots:** our 3 outfield players nearest their carrier at that step, fixed for the window.
  **Window ends:** we win it back, play stops (`game_mode != 0`), or 10 s (100 steps).
- **Residual:** each step a hunter does the AI's move by default (`shadow`); the policy learns when to
  overrule it (tackle now, change angle, hold). One way: an extra binary head "overrule", and when it is
  0 the action is mapped from the shadow command; when 1 the policy's own action is used.
- **Reward (proposal):** +1 won back within the window; −1 they carry it into our third (x < −1/3 in
  raw units, our goal at x = −1); −0.02 per overrule step; 0 at time-out.
- **Training starts** from real "just lost it" moments, not whole matches: harvest snapshots at the
  trigger from whole matches with our side playing gegenpress (setters as in `manager/gegenpress_test.py`
  `_run`), opponents on the working habits (§1.3), and reload them per episode.
- **Done =** pass mark B (§4).

### 2.4 Piece C: `Aggressive_MF` as low block's counter carrier (a test, no training)
- **Trigger:** we win the ball in open play in our half (raw ball x < 0), our side playing low block
  (setters as in `manager/low_block_test.py` `_run`, `ours == "lowblock"`). **Slot:** our carrier at that
  step. **Window:** up to 5 s or until he passes / loses it / play stops; then the AI takes over (it
  passes and shoots; `Aggressive_MF` cannot).
- **Measure on replayed regains** (paired: same snapshot, AI carrier vs policy carrier): reach the final
  third (raw x > 1/3) within 10 s; ball lost within 10 s; our xG within 10 s.
- **Done =** pass mark C (§4), or a diagnosed negative.

### 2.5 Piece D: set pieces (one fixed taker)
- **D1 (measurement, no code in the engine):** from saved traces (`runs/gegenpress_test/npz`,
  `runs/low_block_test/npz`, files `m_<arm>_<seed>.npz`, keys `game_mode`, `ball`, `owned_team`,
  `shots`), count per match our free kicks in their half (`game_mode == 3` start with ball x > 0 for
  us) and our xG from shots within 10 s of one. This says how much there is to win before any training.
- **D2 (engine lever):** `TeamAIController::SetPieceTaker(int player)` (new; `player` in observation
  order, −1 = engine default) used in `PrepareSetPiece` instead of the closest player when set; Python
  `set_piece_taker(side, player)` in `football_env_core.py` + `football_env.py`, following
  `set_counter` / `set_on_ball_style` exactly. Inert check required (§3.1).
- **D3 (policy):** free kicks in their half first. Trigger: our free kick (`game_mode == 3`, we take
  it, ball x > 0). Slots: the taker + 2 nearest team-mates. Window: until open play has run 5 s, the ball
  is lost, or a shot. Reward (proposal): xG of our shot in the window (project xG table), −0.3 ball lost.
  Training starts: spawn free kicks at random spots in their half (engine snapshot, or a scenario
  built like `academy_corner.py`). Rodrigo's `assist` (pass then shoot) is the natural warm start.
- **D4:** corners, same setup (trigger `game_mode == 4`); **D5:** penalty taker only, if nearly free
  (`game_mode == 6`; 0.04 per match, so very little to win).

---

## 3. Oversights to look for

### 3.1 Inert check, every engine or env change (happened: several levers needed it)
Goes wrong: a change meant to be "off by default" alters ordinary matches; every later comparison is
then against a different game. Quiet because matches still look normal. Check:
`PYTHONPATH=<engine>:upstream:. python -m manager.marking_check --inert-trace ref.npz` on the old build,
the same on the new one, then `python -m manager.marking_check --compare ref.npz new.npz` →
`INERT: identical`. For piece A, the same idea at env level: a match with `set_policy_slots(())` every
step equals a match with no policy code.

### 3.2 Wrong engine imported (happened)
Goes wrong: an older installed gfootball, or the live build dir, is used instead of the build you meant.
Quiet: everything runs. Check: start every command with `PYTHONPATH=<pinned engine>:upstream:.`; pin a
build by copying `libgame.dylib` / `.so` into its own folder (see `ops/local/engine_style1`, a folder
of symlinks plus a copied library) so a rebuild cannot change a run in progress.

### 3.3 Snapshots under `OutfieldEnv` (never tried)
`situation_replay` uses `get_state` / `set_state` on the raw env. Under `OutfieldEnv` the wrapper keeps
its own state (masks, kick wind-ups, step counters). Quiet failure: the replay continues from a
snapshot but the wrapper thinks it is mid-kick or at step 0. Check: reload one snapshot twice with the
same actions and compare the next 100 steps of `obs["actor"]`: must be identical.

### 3.4 Leakage and pairing
- **Train/test overlap:** a policy trained on snapshots from seeds X must be tested on other seeds.
  Keep a written seed list per use (screen, training, counted run).
- **SE over situations:** situations from one match are correlated. Average per match first, then mean
  ± SE over matches (as `situation_replay._per_match` does).
- **Tuning on the test set:** choose weights on screen seeds; the counted run uses fresh seeds and a
  pass mark frozen before it (dated, `sha256` of the pre-registration and the script, committed). See
  `runs/gegenpress_test/PREREGISTERED.md` + `frozen.sha256` for the format.

### 3.5 Every free ending becomes the policy (happened, Rolando's own log)
Kick it out, stall to time-out, keeper catch counted as success: each was learned when it paid. For
hunters: a foul (free kick to them) ends the window; it must not count as "won back". For set pieces:
a pass backwards that keeps the ball must not be paid like a shot.

### 3.6 Sides, units, signs
Raw x runs −1 (our goal) to +1 (their goal) for the left team; metres ≈ raw × 52.5 (x) in
`manager/situation_replay.py`, 54.4 in `manager/probe_report.py` (`frame`). Slots are observation order
(`manager/slots.py`), never role labels. `get_shadow_commands(left_team)` takes a bool.

### 3.7 Handover quirks
The AI may keep a stale plan after handback (a run target, a marking order) or the policy may inherit
a kick wind-up. Check both directions on a short game: a player handed over mid-kick, and a player
handed back mid-run (§2.2 behaviour 2).

### 3.8 The plain AI is the wrong opponent for training
A policy trained only against plain engine opponents learns plain opponents (Tejas hit this with
styles). Train and test against the working habit opponents (§1.3).

### 3.9 Platform
Linux and macOS builds play different matches from the same seed. Never compare a number from your
machine with one from Tejas's; compare arms on one machine.

### 3.10 Files not to touch
`manager/gegenpress_test.py`, `manager/low_block_test.py` and their `runs/*/PREREGISTERED.md` are frozen
(sha256). `docs/DECISIONS.md` is Tejas's. Engine habit code (`SetOnBallStyle`, styles 3–8 in
`elizacontroller.cpp`) is being changed on `attack-run`: don't edit it; pull it.

### 3.11 Project conventions
Report mean ± SE over matches with n; "(want ↑/↓)" in table headers; 🟢/🔴 beyond 2 SE. No AI
attribution lines in commits (no Co-Authored-By, no "Generated with"). Don't commit `runs/` data or large
`.pt` files unless Tejas asks for a specific one.

---

## 4. Pass marks (all **proposals**, Tejas's call; freeze before each counted run)

- **A:** inert at env level (identical match with no slots handed over) AND handback check passes AND
  1 match switching every 2 s completes. Control that should fail: hand a slot to `FollowAI` (idle on
  every head) for a whole match; the team must play visibly worse (e.g. that player's distance covered
  falls), proving the handover really took control.
- **B:** in whole matches, our side gegenpress, opponents on each working habit, 40 seeds per habit:
  won back within 10 s higher than the engine press by > 2 SE, AND xG against not higher by > 2 SE,
  AND team length not longer by > 2 SE. Control: a hunter policy with random weights must not pass
  (if it does, the measure is broken).
- **C:** on replayed deep regains, ≥ 20 matches: final-third reach within 10 s higher than the AI
  carrier by > 2 SE AND ball lost within 10 s not higher by > 2 SE. A fail is a result: "it carries in
  4 v 4 drills but not into an 11 v 11 hard-AI block", with where it breaks.
- **D:** after D1 shows how much xG there is: free kicks in their half, 40 seeds, our xG from them higher
  than the engine taker by > 2 SE, AND their xG within 10 s of our free kick not higher by > 2 SE.

What each outcome means: B pass → gegenpress gets a press that wins the ball (its one weak link);
C pass → low block's counter works and the cycle against gegenpress gets stronger; D pass → value
in every match regardless of style; any fail with a diagnosis → the manager keeps the engine version.

---

## 5. How to report back
- File: `docs/policies/REPORT.md` on `moment-policies`. Sections in this order: verdict per piece
  (one line each), tables (want ↑/↓, mean ± SE, n), what broke and why for every fail, what is next.
- Commit code, pre-registrations, `summary.md` files; not raw `runs/` data or `.pt` files (ask first).
- Push `moment-policies`; never push to `attack-run` or `mappo-of` from this job.

## 6. What happens with the work afterwards
Tejas's manager calls a policy only through `MomentPolicy.act` and `OutfieldEnv.set_policy_slots`.
Those two signatures, the trigger definitions in `docs/policies/CONTRACT.md`, and the trace format of
`manager/engine_styles.play` must not drift. If one has to change, change `docs/policies/CONTRACT.md`
and the contract test in the same commit and tell Tejas first. Run
`PYTHONPATH=upstream:. python -m pytest tests/test_policy_contract.py -q` at the start of every session
after `git fetch origin attack-run`, and check the files listed in `docs/policies/CONTRACT.md` §6.
