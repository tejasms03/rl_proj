# Brief: copy the game's AI into the MAPPO actor (imitation learning)

For O1 (outfield / MAPPO). Repo `github.com/tejasms03/rl_proj`. Your branch is `mappo-of`. Written
2026-12-03 on the `ppo` branch at commit a12c50c. Every file, function and number below was checked
against the code or a real run. Wherever something is a guess, a proposal or an estimate, it says
so.

Terms used throughout:
- **Game AI / engine AI**: the built-in C++ players of Google Research Football (GRF).
- **Imitation learning / behaviour cloning (BC)**: train a network to predict the action an expert
  took, from what the expert saw. Plain supervised learning.
- **Label**: the expert's action at one step, converted into your five heads.
- **Head**: one output of your actor (move, speed, ball, defend, power).

---

## 0. The job in one paragraph

Record matches where the game AI plays both teams at equal strength. The engine now reports, for
every player at every step, the command the AI chose. Convert those commands into your actor's five
heads. Train your existing `mappo.model.Actor` to predict them (plain supervised learning, no
rewards). Then check that the copied team really plays like the AI: let it play 32 matches against
the untouched AI and compare goals and behaviour.

**Done** means four things:
- a `checkpoint.pt` and `actor.pt` that load with `python -m mappo.run --set run.init_from=...`
  and `mappo.runner.load_actor`;
- a report with the pass marks below filled in;
- the code on `mappo-of`;
- a line in your `outfield/checkpoint_log.md`.

**A clear negative result is a valid outcome.** "The copy predicts the AI's moves well on held-out
matches but loses by 1.5 goals once it plays by itself" is a useful answer, as long as it is shown
cleanly with its controls. It tells us whether this route can give V3 its base team.

## 1. Background you need (and only that)

### The project

GRF 11 v 11, 0.1 s per step, 3,000 steps per match. The goal is a manager network that gives a
trained team tactical instructions (V3). The manager can only be as good as the team it instructs,
so we need a team that already plays well. You train that team (MAPPO, `mappo/`). The manager is
M1's job.

### Why this job exists

All numbers below are measured. SE = standard error over matches.

- **Our rule-based team loses to the hard AI at equal player stats.** Goal difference −1.18 ± 0.09
  per match (`runs/probe_fair`, 192 matches, both sides at difficulty 0.95, on M1's machine).
- **The gap is behaviour, not player quality.** Equal stats barely moved it:
  - balls lost in our own half per match: ours 12–20, the AI's 3–8;
  - ball won back at 35–45 m from our goal, versus 56–66 m for the AI;
  - our average pass is 8–9.5 m, the AI's 11–12 m.
- **The engine's "difficulty" does two things.** It sets the AI's brain, and it also scales every
  player's stats on that team by 0.3 + 0.7 × difficulty (`Player::GetStat`), whoever controls the
  player. So every comparison here uses 0.95 on both sides.
- **The AI is a hand-written C++ program, not a learned one.** Two classes do the work:
  - `TeamAIController`: formation, marking, offside trap, team pressure;
  - `ElizaController`: scoring the odds of each pass, support runs, hunting the ball.
- **It is a fair ceiling.** Game AI vs the same game AI at 0.95: +0.00 ± 0.22 goals (32 seeds,
  `grf_tools/side_bias.py`). So the wrapper has no left-side lean.

Decision (`docs/DECISIONS.md`, 2026-12-03): copy the AI's behaviour into a learned team. That team
becomes V3's base team, and MAPPO then fine-tunes it to follow instructions.

### What already exists (on `ppo`, not yet on `mappo-of`)

**Engine patch: the labels.** The engine records the last command each player's controller chose.

- Python call: `env.unwrapped.get_last_commands(side)`, where side is `'left'` or `'right'`. Through
  `OutfieldEnv` it is `self._env.unwrapped.get_last_commands("left")`.
- It returns float32 `[11, 7]` in observation order. The columns are
  `FootballEnvCore.COMMAND_COLUMNS`:
  `('function_type', 'use_movement', 'dir_x', 'dir_y', 'velocity', 'n_choices', 'external')`.
- `function_type` indexes `FootballEnvCore.FUNCTION_TYPES`:
  `('none', 'movement', 'ball_control', 'trap', 'short_pass', 'long_pass', 'high_pass', 'header',
  'shot', 'deflect', 'catch', 'interfere', 'trip', 'sliding', 'special')`.
- `n_choices` counts the choices so far. **A new choice happened this step when it went up.**
- `external` = 1 when an agent controller chose. It must be 0 in your data: 0 means the AI chose.
- Code: `upstream/gfootball/env/football_env_core.py` (`get_last_commands`),
  `upstream/gfootball/env/football_env.py`, and the C++ in `upstream/third_party/gfootball_engine/`
  (`ai.cpp`, `src/onthepitch/match.cpp`, and in `src/onthepitch/player/humanoid/` the files
  `humanoid.cpp`, `humanoidbase.cpp`, `humanoidbase.hpp`).
- **Play is unchanged by the patch.** Positions were identical before and after the rebuild
  (`grf_tools/engine_ref.py`).

**`OutfieldEnv(..., ai_slots=range(1, 11))`.** This leaves outfield slots 1–10 to the game AI. Slot
0, the keeper, is the AI already. Through it you get your own 960-wide actor rows for AI-played
players, which is exactly the input your network needs.

**Measured label checks.** One AI-vs-AI match at 0.95 both, `grf_tools/command_check.py --seed 1`:
- about 0.41 new choices per player per step (one every ~2.4 steps);
- new-choice types: movement 26,448, ball_control 278, trap 53, short_pass 45, high_pass 25,
  long_pass 17, shot 10, interfere 11, deflect 4, plus a few others;
- kick commands by the player on the ball: 57; the ball left him within 1.5 s in 100%;
- the owner lost the ball to a loose ball 94 times; a kick command came in the 1.5 s before in 66%;
- direction: command (x, y) against the player's actual raw direction 0.3 s later gave cos +0.93
  with y flipped for the left team;
- commanded velocity for movement: percentiles 5/25/50/75/95 are 0 / 3.5 / 5 / 8 / 8.

The same check through `OutfieldEnv` with `ai_slots=range(1, 11)` (300 steps, seed 1, both 0.95):
- 0.41 new choices per player per step;
- external max 0.0;
- every slot 0.39–0.42.

**Your branch doesn't have any of this yet.** `mappo-of` (61b4f42) branched before it. Merging
`origin/ppo` into it gives two small conflicts, in `outfield/env/actions.py` and
`outfield/env/env.py`. The exact resolution is in §2.0. It was tested on a scratch copy of
`mappo-of` + `ppo`: these tests pass —
- `tests/test_env_ai_slots.py`, `test_env_actions.py`, `test_mappo_core.py`,
  `test_smallsided.py`, `test_env_rewards.py`, `test_env_wrapper.py`;
- the 300-step label check above.

### Your code this touches (names as on `mappo-of`)

- `mappo/model.py` `Actor(cfg.model)`:
  - input `[B, k·960]`;
  - `forward` returns `(logits {move 17, speed 3, ball 8, defend 5}, alpha, beta)`;
  - `ROW = 960` = `observation.ACTOR_SIZE` (869) + `instructions.SIZE` (91).
- `mappo/distributions.py` `ActionDist(logits, masks, alpha, beta)` with `.logp[head]` (masked
  log-softmax).
- `mappo/runner.py`:
  - `Runner(cfg)` builds actor, critic and value norm;
  - `Runner.save(path)` writes `checkpoint.pt`;
  - `Runner.export_actor(path)` writes `actor.pt`;
  - `Runner.init_weights(path)` is what `run.init_from` calls (it loads actor, critic, value
    norm);
  - `load_actor(path)`.
- `mappo/presets.py` `get("11v11")`: `11_vs_11_easy_stochastic`, `ai_on_ball=True`, `sampler=True`,
  stage C.
- `outfield/env/actions.py`:
  - `HEADS`, `BALL = ("none", "short_pass", "high_pass", "long_pass", "shot", "curl_shot", "chip",
    "through_ball")`, `DEFEND = ("none", "pressure", "team_pressure", "sliding", "keeper_rush")`,
    `SPEED = ("walk", "sprint", "close_control")`;
  - `move_vector(k)` / `direction_index(dx, dy)`: team frame, x toward their goal, y up. Checked
    values: `direction_index(1,0)=1`, `(0,1)=5`, `(-1,0)=9`, `(0,-1)=13`;
  - `masks(raw, possession_team, present, keeper_agent, ai_slots=())` (after the merge).
- `outfield/env/env.py` `OutfieldEnv`:
  - `obs = {"actor": [11, 960], "state": [2016], "present": [11], "masks": {head: bool[11, n]}}`;
  - `env.raw_list[0]` is the raw observation;
  - `env.possession.team` is the 1 s possession memory.
- `outfield/env/instructions.py`:
  - `Memory` fills the last 6 instruction columns (85–90): the last 3 button classes pressed,
    time since touch, possession change, instruction just changed;
  - `ACTION_CLASSES = ("none", "pass", "shot", "defend")`;
  - with `sampler=None` and no instructions, columns 0–84 are zeros.

Tools on `ppo` to reuse as templates (you get them with the merge):
- `manager/engine_styles.py` `play()`: AI-vs-AI recording in the format the behaviour report reads;
- `manager/probe_report.py` `side_metrics(d, side)`: the behaviour statistics;
- `grf_tools/command_check.py`.

## 2. Exactly what to build

New file names are **proposals**: rename if you like, but keep the interfaces marked **PINNED**.
Everything runs from the repo root with `PYTHONPATH=upstream:.` in the `grf` conda env.

### 2.0 Get the engine and the labels onto your branch (blocker)

1. `git fetch origin && git checkout mappo-of && git merge origin/ppo`
2. Resolve `outfield/env/actions.py` by keeping both sides. `Adapter.__init__` becomes:

   ```python
   def __init__(self, ai_on_ball: bool = True, keeper_agent: bool = False, ai_slots=(),
                fetch_first_touch: bool = False):
       self.ai_on_ball, self.keeper_agent = ai_on_ball, keeper_agent
       # Slots the game's AI plays all the time (as slot 0 when keeper="builtin").
       self.ai_slots = set(ai_slots) | (set() if keeper_agent else {0})
       # (your fetch_first_touch comment)
       self.fetch_first_touch = fetch_first_touch
       self.touched = False
   ```

   The rest of the file auto-merges: `commands()` keeps `if i in self.ai_slots:`, which equals
   your `i == 0 and not self.keeper_agent` when `ai_slots` is empty.
3. Resolve `outfield/env/env.py` by keeping both:

   ```python
   self.ai_slots = tuple(sorted(set(ai_slots)))
   assert all(1 <= i < N for i in self.ai_slots), "ai_slots: outfield slots 1-10 (use keeper= for slot 0)"
   self.adapter = act.Adapter(ai_on_ball=ai_on_ball, keeper_agent=self.keeper_agent,
                              ai_slots=self.ai_slots, fetch_first_touch=False)
   # (your fetch_p comment)
   self.fetch_p = float(fetch_first_touch)
   self._fetch_rng = np.random.default_rng([seed, 4242])
   ```

4. Rebuild the engine: `./build.sh`. This installs the C++ engine into the `grf` env. Without it,
   the Python side has `get_last_commands` but the engine doesn't (see trap 3.2).
5. Run the tests and the label check (§4, P0).

### 2.1 `mappo/imitate_labels.py`: commands → heads (pure functions, no engine)

**PINNED**:

```python
def heads_from_commands(prev: np.ndarray, now: np.ndarray) -> dict[str, np.ndarray]
```

Inputs are `get_last_commands("left")` at step t−1 and step t, each `[11, 7]`. It returns:

- `"move"`: int[11] in 0..16. If `velocity < V_IDLE`, the label is 0. Otherwise it is
  `direction_index(dir_x, dir_y)`, with no flip for the left team (trap 3.3).
- `"speed"`: int[11]. `sprint` if `velocity >= V_SPRINT`, `close_control` if
  `V_DRIBBLE_LO <= velocity < V_DRIBBLE_HI`, else `walk`.
- `"ball"`: int[11]. This is a kick **only on the step a new choice was made** (`now[:,5] >
  prev[:,5]`) and its type is one of these:

  | engine type | `BALL` label |
  |---|---|
  | short_pass | short_pass |
  | long_pass | long_pass |
  | high_pass | high_pass |
  | shot | shot |

  Otherwise the label is `none`.
- `"defend"`: int[11]. `sliding` on a new `sliding` choice, else `none`.
- `"use"`: dict head → bool[11]. Which labels to train on (rules below).
- `"new"`: bool[11].

Constants, all **proposals** (confirm them against the velocity histogram of your own data, plan
step 12):
- `V_IDLE = 1.0`;
- `V_DRIBBLE_LO, V_DRIBBLE_HI = 2.5, 4.25`;
- `V_SPRINT = 6.5`.

The measured values cluster at 0, 3.5, 5 and 8, plus a few small values from 0.1 to 1.1.

`"use"` rules (proposals):
- `move` and `speed`: every step;
- `ball`: every step, **except** the 10 steps after a kick label for that player. This mirrors your
  adapter's 1 s kick wind-up, during which the policy's choice is ignored;
- `defend`: every step;
- `header`, `deflect`, `trap`, `catch`, `interfere`, `trip`, `special`: the ball head is not used
  on those new-choice steps. Movement still is.

Never-labelled choices (there's no engine equivalent):
- `curl_shot`, `chip`, `through_ball`;
- `pressure`, `team_pressure`, `keeper_rush`.

They will come out near zero after cloning. Say so in the report. MAPPO can unlock them later.

Power (Beta): no label, so leave it out of the loss.

Write `tests/test_imitate_labels.py`, with hand-made `[11, 7]` arrays:
- direction (1, 0) → move 1;
- (0, 1) → 5;
- velocity 8 → sprint;
- velocity 0 → move 0;
- a kick on a new choice → ball label set;
- the same kick with no new choice → `none`;
- external = 1 → assertion error.

### 2.2 `mappo/imitate_record.py`: record AI-vs-AI matches

`python -m mappo.imitate_record --seeds <list> --jobs 6 --out runs/imitation/data`

One process per match (`multiprocessing` spawn, as in `manager/engine_styles.py`). The env:

```python
OutfieldEnv("11_vs_11_stochastic", seed=seed, sampler=None, ai_on_ball=False,
            ai_slots=range(1, 11),
            config={"left_team_difficulty": 0.95, "right_team_difficulty": 0.95})
```

Each step:
1. send all-zero actions (as `engine_styles.play` does);
2. read the commands with `env._env.unwrapped.get_last_commands("left")`.

`m_<seed>.npz` must contain these keys (**PINNED**, so the trainer and the report agree):

| key | shape | dtype | what it holds |
|---|---|---|---|
| `actor` | `[T, 11, 960]` | float16 | `obs["actor"]` at the step the decision was made |
| `cmd` | `[T, 11, 7]` | float32 | the commands after that step's `env.step` (trap 3.4 says which pairs) |
| `mask_<head>` | `[T, 11, n]` | bool | **recomputed as if our network played**: `actions.masks(raw, env.possession.team, obs["present"], keeper_agent=False)` with no `ai_slots` (trap 3.5) |
| `present` | `[T, 11]` | bool | |
| `owner` | `[T, 2]` | int | `ball_owned_team`, `ball_owned_player` |
| `ball` | `[T, 3]` | float | |
| `left_dir` | `[T, 11, 2]` | float | |
| `game_mode` | `[T]` | int | |
| `score` | `[T, 2]` | int | |

Also write one JSON line per match to `runs/imitation/data/matches.jsonl`: seed, goals, steps,
seconds, megabytes.

**Resume:** skip the seeds already in `matches.jsonl`.

**Seeds** (proposal; any disjoint sets will do):
- training matches: 1001–1032 (start with 32; see where the plan stops itself);
- held-out label matches: 5001–5008;
- play-evaluation matches: 9001–9032.

Never train on 5xxx or 9xxx.

### 2.3 `mappo/imitate_train.py`: behaviour cloning into your Actor

`python -m mappo.imitate_train --data runs/imitation/data --train 1001-1032 --heldout 5001-5008 --out runs/imitation/bc/<name>`

1. Build `cfg = presets.get("11v11")` and `runner = Runner(cfg)`. This gives exactly the
   actor / critic / value-norm shapes that `run.init_from` will load later. `stack_frames` must
   stay 1 (trap 3.9).
2. Loss: the sum over heads of the masked cross-entropy, using
   `ActionDist(logits, masks, alpha, beta).logp[head]` at the label, weighted by `use[head]`. Only
   slots 1–10 count, and only where `present`.
3. Report per-head accuracy on the held-out matches every epoch: top-1 accuracy, and for move also
   "within one sector (±22.5°)".
   - Choose the epoch by **held-out label loss**, never by play results.
   - Each head is around 0.1–0.3 of its frequent classes (an estimate). Weighting rare classes
     (kicks) is allowed, but report it.
4. Save the outputs:
   - `runner.save(out / "checkpoint.pt")`;
   - `runner.export_actor(out / "actor.pt")`;
   - `metrics.jsonl` (one row per epoch);
   - `config.json`.

   The critic and value norm stay freshly initialised. Say so in the report (trap 3.11).

### 2.4 `mappo/imitate_eval.py`: does the copy play like the AI?

`python -m mappo.imitate_eval --actor runs/imitation/bc/<name>/actor.pt --seeds 9001-9032 --jobs 6 --out runs/imitation/eval/<name>`

- Load the actor with `mappo.runner.load_actor`.
- Build the env as in 2.2, except `ai_slots=()`. Outfield slots 1–10 are played by the copied
  actor, greedy (argmax over the masked logits) and also sampled. The keeper stays AI. The opponent
  is the untouched AI at 0.95.
- Keep `ai_on_ball=False` for the main result: the copy must also carry the ball. The
  `ai_on_ball=True` run is a secondary row.
- Record in `manager/engine_styles.py play()`'s npz format: `ball`, `owned_team`, `owned_player`,
  `mem_team`, `left`, `right`, `left_dir`, `right_dir`, `game_mode`, `score`, `shots`,
  `roles_left`, `roles_right`. Then `manager.probe_report.side_metrics(d, 0)` gives the behaviour
  numbers.
- Same script, `--control random`: the same matches with your `mappo.evaluate.random_policy`.
- Same script, `--control untrained`: a freshly built `Actor`.

## 3. Oversights to look for

The ones that already bit this project come first.

### 3.1 Unequal difficulty (happened)

- **What goes wrong:** the first probe ran our side at 0.6 and the AI at 0.95. It looked like a
  2-goal behaviour gap, but about half a goal was player stats.
- **Why it's quiet:** difficulty scales every player's stats, including players your network
  controls. GRF's defaults are left 1.0 and right 0.6, so leaving them out favours the left. Every
  number looks reasonable.
- **Check:** every env you create passes both `left_team_difficulty` and `right_team_difficulty`
  = 0.95. Grep your files for `OutfieldEnv(` and confirm both keys appear in each call.

### 3.2 Stale or wrong engine (happened)

- **What goes wrong:** the `grf` env has an older installed gfootball Python copy (it lacked the
  difficulty switch). Earlier, a wrong engine froze the right team and favoured the left by ~0.9
  goals.
- **Why it's quiet:** `PYTHONPATH=upstream:.` takes the Python from the repo, but the C++ engine
  always comes from the installed `gfootball_engine` package. Python can be new while the engine
  is old.
- **Check** (expected output: the `upstream` path, then `True`):

  ```bash
  PYTHONPATH=upstream:. python -c "import gfootball, gfootball_engine as e; print(gfootball.__file__); print(hasattr(e.GameEnv, 'get_last_commands'))"
  ```

  Rebuild with `./build.sh` after every merge that touches `upstream/third_party/`.

### 3.3 Frames and signs (happened: the y sign)

- **What goes wrong:** the engine's direction and the raw observation's direction differ in the y
  sign (measured):
  - **left team:** raw = (dir_x, −dir_y) → cos +0.93 (y as is: +0.49);
  - **right team:** raw = (−dir_x, dir_y) → cos −0.94 as is, i.e. mirrored.
- **Where it lands:** your move head is in the team frame with **y up** (`move_vector` docstring:
  "+y up = engine frame"). So for the **left team the label is `direction_index(dir_x, dir_y)`
  with no flip**. This conversion is derived, not yet measured in your format: plan step 13
  measures it.
- **Why it's quiet:** a flipped y still gives a team that runs, just mirrored top to bottom. Head
  accuracy can look fine on symmetric moves.
- **Check:** for movement labels with velocity ≥ 5, compare `direction_index(label)` with
  `direction_index` of the player's actual velocity 3 steps later in metres
  (`left_dir * (54.4, -83.6)`). The sector must match within ±1 for a large majority. Proposal:
  ≥ 80%. Try the flipped version too: it must be clearly worse.
- **Only record the left team.** `OutfieldEnv` builds 960 rows for the left team only. Right-team
  labels would need mirrored rows that don't exist.

### 3.4 Off-by-one between the observation and the label

- **What goes wrong:** `obs["actor"]` returned by `env.step` at step t is what the players see
  **before** their next choice. The command they chose in reaction shows up in
  `get_last_commands` **after the next** `env.step`.
- **The rule:** pair obs_t (returned by step t) with the commands read after step t+1. Check with
  `n_choices` that the choice happened in that step.
- **Why it's quiet:** pairing one step late gives the network the answer. The player is already
  moving that way, so `self.vel` leaks the label. Accuracy looks great, and the team collapses in
  play.
- **Check:** shift the pairing by +1 and by −1. The pairing that leaks scores suspiciously higher
  on move. Report all three, and use the causal one: obs before the choice.

### 3.5 Masks recorded for the wrong controller

- **What goes wrong:** with `ai_slots=range(1, 11)`, `obs["masks"]` lets slots 1–10 choose only
  index 0, because they're "AI". Training against those masks makes every label illegal: zero
  gradient, or NaNs.
- **Why it's quiet:** `ActionDist` forces choice 0 legal on fully masked rows, so nothing crashes.
  The loss just looks flat.
- **Fix:** store masks recomputed with `actions.masks(..., keeper_agent=False)` and no `ai_slots`.
- **Check:** count labels that fall outside the recomputed mask, per head. Expect move and speed
  0%. Ball: kicks are allowed only when `ball_reachable`. A few percent is fine; report it and drop
  those from the ball loss.

### 3.6 Inputs the copy will see differently when it plays (distribution shift)

- **What goes wrong:** two parts of the 960-row depend on **what our network pressed**:
  - `self.sticky` (13 held buttons: 8 directions, sprint, dribble, keeper_rush, pressure,
    team_pressure);
  - `memory[0:3]`, instruction columns 85–87: the last 3 button classes pressed.

  When the AI plays, the adapter sends `builtin_ai`, so these are (mostly) zero in your data. When
  your actor plays, they fill up: it presses sprint, passes, and so on.
- **Why it's quiet:** held-out accuracy is computed on AI data, where these inputs match. The
  shift only shows up in play.
- **Check:** compare the per-column mean of those columns between the recorded data and 2 matches
  played by the cloned actor. Any column that differs by > 0.1 is a problem.
- **Fix options** (your call, report which):
  - (a) rebuild them in the training data from the previous steps' labels: sprint bit = previous
    speed label is sprint; memory classes from kick labels via
    `instructions.ACTION_CLASSES` / `actions.KICK_CLASS`;
  - (b) zero those columns both in training and in play inside a thin wrapper. This changes what
    MAPPO sees later, so it must then stay forever. Agree it with M1 first.

### 3.7 Splitting by the wrong unit

- **What goes wrong:** steps from one match are strongly correlated. A random step split leaks
  near-duplicate states into the test set.
- **Rule:** split by **match** (seed). SE for play results is over matches, never over steps.
- **Check:** the held-out seeds (5xxx) never appear in the training loader. Assert it in code.

### 3.8 Tuning on the test

- **What goes wrong:** the 32 play-evaluation matches (9xxx) are the test.
- **Rule:** choose the epoch, the class weights and the velocity cut-offs only on training and
  held-out label data. If you look at play results and then change something, say so and re-run on
  fresh seeds (9101–9132).
- **Rule:** write the pass marks into `runs/imitation/PREREGISTERED.md` before the first play
  evaluation. Commit it.

### 3.9 Shapes that must match for the warm start

- **What goes wrong:** `run.init_from` → `Runner.init_weights` loads actor, critic and value norm
  with strict shapes. Training with `stack_frames` ≠ 1, a different `pool`, or different hidden
  sizes than the preset you'll fine-tune with makes it fail on load. Worse, you might "fix" it by
  changing the preset.
- **Check:** after training, run `python -m mappo.run --preset 11v11 --set run.updates=1
  run.init_from=runs/imitation/bc/<name>/checkpoint.pt`. It must load and run one update.

### 3.10 The label is sticky

- **What goes wrong:** `get_last_commands` holds the **last** choice until a new one (~every 2.4
  steps). For movement that is still what the player is doing, so it's fine to use every step. For
  kicks it is not: the step after a pass still says `short_pass`. Labelling it again teaches
  repeated pressing.
- **Check:** count ball labels per real kick. It should be 1, by construction from the `n_choices`
  rule in 2.1.

### 3.11 A fresh critic can erase the copy during fine-tuning

- **What goes wrong:** the BC checkpoint has a trained actor and a random critic. The first PPO
  updates use noisy advantages and can move the actor far from the copy.
- **Why it's quiet:** rewards still rise a bit, but the team no longer plays like the AI.
- **Check (for the later fine-tune, not this job's pass):** re-run `imitate_eval` on the fine-tuned
  actor at updates 0, 50 and 200. Report how far play moves from the copy. A critic-only warm-up is
  a possible fix but doesn't exist in your config: proposal only.

### 3.12 Never-labelled choices

- **What goes wrong:** `curl_shot`, `chip`, `through_ball`, `pressure`, `team_pressure` and
  `keeper_rush` have no engine equivalent, so BC pushes their probability toward zero. That is
  expected.
- **Check:** report their mean probability on held-out data, and don't call it a bug.

### 3.13 Drift correction (DAgger): now possible (engine patch 2026-12-05)

- **What goes wrong:** a copy trained only on the AI's own games never sees the situations its
  own small mistakes lead to, so in play it can drift into states it has no answer for.
- **The fix exists now:** config `shadow_commands: 1` makes the engine ask a throwaway copy of
  the AI what it would do for each player *our network* controls, at that player's choice
  moments. Read it with `env._env.unwrapped.get_shadow_commands("left")` →
  float32 `[11, 9]`, columns `FootballEnvCore.SHADOW_COLUMNS`:
  `('function_type', 'use_movement', 'dir_x', 'dir_y', 'velocity', 'n_choices', 'external',
  'checks', 'agree')`. The first six mean exactly what they mean in `get_last_commands`, so
  `heads_from_commands` works on them unchanged; `n_choices` counts the AI's answers.
- **Measured (M1's machine, `grf_tools/shadow_check.py`, seeds 1-2):** asking changes nothing in
  the game (positions identical, with AI players and with random agent players); the copy equals
  the real AI at 18,706/18,706 checks. The answer is the AI's *first* (most preferred) command:
  same type as what it then executed 86-88% of the time, kicks 95-100%, direction cos median 1.00.
  Most differences are "wanted to tackle / control the ball, did a move": harmless for your heads.
- **How to use it (only if P1 passes and P2 fails):** play the cloned actor with
  `shadow_commands: 1`, label its own states with the shadow answers, add them to the training
  set, retrain, repeat (2-3 rounds). A kick the AI wanted counts only where the ball mask allows.
- **Check:** `PYTHONPATH=upstream:. python -m grf_tools.shadow_check --seeds 1 2` must print
  `Patch checks A-C: PASS` on your machine after `./build.sh`.

### 3.14 Imitation may plateau on a coarse action space

- **What goes wrong:** the AI acts with continuous directions and animation-level commands. You
  have 16 directions and 3 speeds.
  - Some of its skill (fine angles, trap and ball_control touches) can't be expressed.
  - Hand-written formation logic is in the AI's choice of target position, which only shows up
    through movement.
- **What to do:** if held-out accuracy stops improving from 16 to 32 matches, that is the ceiling.
  Report it. It's not a bug to chase.

### 3.15 Platform

- **What goes wrong:** Linux and macOS engine runs aren't bit-identical. Don't compare single
  matches across machines. Compare means ± SE.
- **macOS + torch:** see the OpenMP note in `environment.yml`.

### 3.16 Disk and memory

- **What to expect:** one match is 3,000 × 11 × 960 values. That's ~63 MB raw at float16 (a
  calculation, not measured; compression will shrink it). Measure after the first match (plan
  step 11) before recording 40.
- **Fix if too big:** store only slots 1–10, or keep the training set on disk and read it in
  chunks.

### 3.17 Files not to touch

These are other people's or shared. Put requests to M1 in your report instead.
- `upstream/` (except running `./build.sh`);
- `manager/`, `grf_tools/`, `ppo/`;
- `rl/` (M1's private folder);
- `docs/DECISIONS.md` (M1 keeps it).

Your own `mappo/`, `outfield/checkpoint_log.md` and new `tests/` files are yours.

### 3.18 Conventions

- Commit to `mappo-of`.
- No "Co-Authored-By" or "Generated with" lines in commit messages.
- Don't commit `runs/` data (it's git-ignored).
- Report in the `outfield/checkpoint_log.md` style: plain language, numbers with SE and n.

## 4. Pass marks

Every threshold here is a **proposal and M1's call**. Write the final values into
`runs/imitation/PREREGISTERED.md` before plan step 26, and don't change them afterwards.

| ID | What | Pass (proposal) | Control that should fail |
|---|---|---|---|
| P0 | Labels and engine are right | `get_last_commands` exists; external max 0; new choices 0.35–0.47 per player per step; direction sector match (3.3) ≥ 80% and the flipped version clearly lower; label outside the recomputed mask: move/speed 0% | flipped y (3.3) |
| P1 | The copy predicts the AI on held-out matches | move top-1 ≥ 60% and within ±1 sector ≥ 85%; speed ≥ 75%; ball: recall of "kick" on reachable-ball steps ≥ 50% with kick precision ≥ 50% | the same training with labels shuffled across steps of the same match: must drop to the majority-class rate |
| P2 | The copy plays: goal difference vs the untouched AI, 32 matches, both 0.95, greedy, `ai_on_ball=False` | better than our rule-based team: GD > −1.18 by more than 2 SE. Stretch: GD ≥ −0.5 | random actor and untrained actor, same seeds: should lose heavily |
| P3 | The copy behaves like the AI (`side_metrics`, side 0) | losses in own half per match and regain height closer to the AI's (3–8, 56–66 m) than to our rule-based team's (12–20, 35–45 m); pass length ≥ 10 m | random / untrained actor |

Reference row (measured): the AI itself in our wrapper, 0.95 both, gives +0.00 ± 0.22.

What each outcome means:
- **P1 and P2 pass:** this is V3's base team. Next comes MAPPO fine-tuning from it, then
  instruction RL.
- **P1 passes, P2 fails:** the copy predicts but drifts once it plays (3.13). This is the expected
  failure. The next step is DAgger rounds with `shadow_commands: 1` (§3.13).
- **P1 fails:** most likely a pipeline bug (3.3, 3.4, 3.5). Fix that first. If the pipeline is
  clean, it's the action-space ceiling (3.14), and we learn the copy can't be the base team as is.
- **P2 passes, P3 fails:** it wins differently from the AI. Still usable. Report it.

## 5. How to report back

Write `runs/imitation/REPORT.md`, plus a summary section appended to `outfield/checkpoint_log.md`.
Sections in this order:

1. What was run: commit, machine, seeds, match counts, time taken.
2. P0 checks with their numbers: velocity histogram, direction match (and flipped), mask
   conflicts, external flag.
3. The label table: count per head class.
4. P1: held-out accuracy per head. The shuffled-label control. The learning curve at 8/16/32
   matches.
5. P2 and P3: the copy, random and untrained, each mean ± SE over matches, plus the reference row.
6. Decisions you made (velocity cut-offs, the 3.6 option, class weights), and anything you changed
   after seeing a result.
7. Requests for M1.

Commit to `mappo-of`:
- code: `mappo/imitate_*.py`, `tests/test_imitate_labels.py`;
- `runs/imitation/PREREGISTERED.md` and `REPORT.md`: force-add only these two (`git add -f`);
- the merge commit.

Do **not** commit `runs/imitation/data` or the `.pt` files. Share the `actor.pt` and
`checkpoint.pt` by drive link.

## 6. What happens with the work afterwards

- **Fine-tuning:** `checkpoint.pt` becomes `run.init_from` for your 11 v 11 MAPPO fine-tune.
  Don't change the actor architecture or the `11v11` preset's model settings between BC and that
  run.
- **The manager:** `actor.pt` (from `export_actor`, loaded by `load_actor`) is what the manager
  will instruct.
- **Instructions:** the copy is trained with all-zero instruction columns (0–84), i.e. "no
  instruction". Keep it that way. Zero instructions = play like the base team is the fallback the
  manager will rely on, so it must not drift.
- **Shared code:** `heads_from_commands` and the `m_<seed>.npz` keys are reused for the DAgger
  rounds and maybe for G's keeper. Keep them stable.
