# Brief: scouting statistics and the readability test (manager, job 2)

Written 2026-12-03 for a teammate working with their own Claude on another machine.
Read this whole file before writing any code. Everything here was measured or decided in the
`ppo` branch of `github.com/tejasms03/rl_proj`; where something is a proposal or an estimate it
says so.

Companion files in this folder:
- `scouting_context_compact.md`: the same context in one page, to paste into a fresh chat.
- `scouting_plan.md`: the numbered steps only.

---

## 0. The job in one paragraph

The manager agent will have to recognise how the opponent is playing (pressing high, sitting
deep, keeping the ball, countering, attacking down the wings, false nine) from what it can see
on the pitch, and pick a counter-tactic. Before anyone trains a manager to do that, we need to
know whether the style can be read at all. Your job: (1) write a small module that turns the
last ~30 seconds of play into a fixed list of numbers describing the opponent ("scouting
statistics"); (2) generate matches against opponents with known styles; (3) test whether a
simple classifier, trained on some matches and judged on other matches, can name the opponent's
style from those numbers. If it can't, the manager's inputs need work before training, and that
is a useful result, not a failure of the job.

What you deliver: two new Python files, one test file, a run folder with data and a short report,
and decision rows. Nothing else in the repository changes.

---

## 1. Background you need (and only that)

### 1.1 The project

- Google Research Football (GRF), patched by us, 11-a-side. One step = 0.1 s of game time.
  A full match = 3,000 steps (300 s of game time; that is what the game calls a match).
- A "manager" chooses a tactic for our team every ~100 steps (about 10 s); players carry it out.
- Six preset tactics exist (`outfield/env/instructions.py`, `PRESETS`):
  `high_press`, `low_block`, `possession`, `counter`, `wing_play`, `false_nine`.
  Each preset assigns duties to players and sets three team dials:

  | preset | line_height | press_trigger | width |
  |---|---|---|---|
  | high_press | 0.8 | 0.9 | 0.5 |
  | low_block | 0.15 | 0.2 | 0.3 |
  | possession | 0.6 | 0.5 | 0.7 |
  | counter | 0.3 | 0.4 | 0.5 |
  | wing_play | 0.5 | 0.5 | 0.9 |
  | false_nine | 0.5 | 0.5 | 0.6 |

### 1.2 The rule-based team (who plays the opponent)

- `manager/scripted_team.py`: `ScriptedTeam` moves our players off the ball to the spot their
  duty says; the game's own AI plays whoever has the ball, and the keeper.
- `FixedPlan(name)` (same file) keeps one preset for the whole match.
- **Always use `ScriptedTeam(dials=True)`.** The default (`dials=False`) is the old team, kept
  only so old results reproduce. The old team ignored the dials and held its kick-off spots, so
  its tactics barely differed. With `dials=True` the team's shape follows line height, width
  and press trigger.

### 1.3 Two teams in one match

- `outfield/env/two_team.py`: `TwoTeamEnv(scenario, seed, left=dict(sampler=...),
  right=dict(sampler=...), config=...)`. Both teams are played by our code.
  - `obs = env.reset(seed=s)` returns `(obs_left, obs_right)`.
  - `obs, rew, terminated, truncated, info = env.step(actions_left, actions_right)`; `obs`,
    `rew`, `info` are pairs.
  - `env.sides[0]` / `env.sides[1]` are each side's view. Pass `env.sides[k]` where team code
    wants `env`, e.g. `team.act(env.sides[k], obs[k], info[k])`.
  - Each side sees itself as the left team attacking toward +x (the engine mirrors the right
    side). `env.sides[0].raw_list[0]` is the raw observation as the left team (us) sees it.
- `manager/style_matrix.py`, function `play()`, is a complete working example of a two-team
  match loop. Copy its loop; don't reinvent it.

### 1.4 What we found so far (so you know why this job exists)

- On the dial-shaped team, a table of our tactic × their style (`runs/style_matrix_dials2`,
  576 matches) showed that choosing a counter per opponent style beats the best single fixed
  tactic by +0.25 ± 0.12 goals per match, cross-validated (2.1 SE, a narrow pass). A
  confirmation on fresh seeds is running on the other machine.
- If that holds, the manager's value comes from reading the opponent's style. Your test says
  whether that's possible from what's visible.
- Known: with `dials=True`, `possession` and `wing_play` produced the same team shape
  (`runs/tactic_shape`: height and width within 2 SE of each other). **Expect the classifier to
  confuse these two.** That is a finding about the presets, not a bug in your code. Report it.

---

## 2. Exactly what to build

Work on a new branch `scouting` made from `origin/ppo`.

### 2.1 `manager/scouting.py` (new)

A class the manager environment will import later. Interface (keep these names; the other
machine will build against them):

```python
FEATURE_NAMES: tuple[str, ...]          # fixed order, one name per number
WINDOW = 300                            # steps (30 s); constructor argument with this default

class Scout:
    def __init__(self, window: int = WINDOW): ...
    def reset(self) -> None: ...        # call at kick-off
    def update(self, raw: dict) -> None: ...
        # raw = OUR side's raw observation for this step (left team = us, we attack +x),
        # i.e. env.raw_list[0] in OutfieldEnv, env.sides[0].raw_list[0] in TwoTeamEnv.
    def features(self) -> np.ndarray:   # float32[len(FEATURE_NAMES)], over the last `window` steps
    def valid(self) -> bool:            # True when the window has enough open-play steps (see 3.5)
```

Rules for this class:
- **Input is only `raw`**, the observation dict of our side. No env object, no `info`, no plan,
  no sampler, no `env.sides[1]`. This is the single most important rule (section 3.1).
- Keep its own possession memory: create an `outfield.env.possession.Possession()` inside the
  Scout and call it on every `update`. Don't read the env's.
- Keep a rolling buffer of per-step quantities and compute window statistics in `features()`.
- numpy only (the `grf` conda env has no scikit-learn; the manager will run this every decision,
  so it must be cheap and dependency-free).

Features to compute (start with these; add or drop if your test shows a reason, and say so in
the report). "Their" = the right team in our raw view. Use only outfield players: drop the row
whose `right_team_roles` value is 0 (goalkeeper); don't assume it is row 0.

| name | definition (open-play steps only, see 3.5) |
|---|---|
| `their_height_def` | mean over steps when WE have the ball of: mean distance of their outfield players from THEIR goal line, metres |
| `their_height_att` | same, steps when THEY have the ball |
| `their_backline_def` | steps we have the ball: mean distance from their goal of their 4 deepest outfield players |
| `their_width_att` | steps they have the ball: mean |y| of their outfield players, metres |
| `their_width_def` | steps we have the ball: same |
| `their_length_def` | steps we have the ball: x-distance between their deepest and most advanced outfield player |
| `their_press` | steps we have the ball AND our carrier is in OUR half: share with any of their outfield players within 3 m of our carrier |
| `their_press_high` | steps we have the ball AND our carrier is in our defensive third (x < −18.3 m): share with any of their outfield players within 3 m of our carrier |
| `their_possession` | share of owned open-play steps that are theirs |
| `their_ball_wide` | steps they have the ball: share with ball |y| > 20 m |
| `their_ball_progress` | steps they have the ball: mean ball speed toward our goal (m/s), from `ball_direction` |
| `their_counter_speed` | after each time they win the ball: metres the ball moved toward our goal in the next 50 steps (5 s), averaged over such events; 0 if none |
| `their_pass_len` | mean length (m) of their completed passes: ball owner changes from one of their players to another of theirs |
| `their_passes` | count of such passes in the window |

### 2.2 Units and directions (get these exactly right)

- Raw positions are in pitch units. Convert to metres with x × 54.4 and y × 83.6 (sign of y
  doesn't matter for anything above except `ball_wide`, which uses |y|).
- In OUR raw view: we attack +x, our goal is at x = −54.4 m, **their goal is at x = +54.4 m**.
  So "their distance from their own goal line" = 54.4 − x_metres. A team sitting deep has a
  SMALL value. Check: in a `low_block` opponent match, `their_height_def` must come out smaller
  than in a `high_press` match. If it's the other way round, the sign is wrong.
- `ball_direction` is per step (0.1 s): multiply by 10 for per second. "Toward our goal" = −x.
- `ball_owned_team`: −1 nobody, 0 us (left), 1 them (right). `ball_owned_player` indexes
  `left_team` rows when 0 and `right_team` rows when 1.
- `game_mode`: 0 = open play. Anything else is a restart (kick-off, goal kick, free kick, corner,
  throw-in, penalty).

### 2.3 `manager/readability.py` (new)

Two subcommands:

```
PYTHONPATH=upstream:. python -m manager.readability record --matches-per-style 20 --jobs 8 --out runs/readability
PYTHONPATH=upstream:. python -m manager.readability fit --data runs/readability
```

`record`:
- For each of the six styles, `--matches-per-style` matches. Seeds: start at 1001 and use
  each seed once overall (style index × matches + k + 1001), so no two matches share a seed.
- Opponent (right): `ScriptedTeam(dials=True)` with `FixedPlan(style)` for the whole match.
- Our side (left): `ScriptedTeam(dials=True)` with `FixedPlan(ours)`, where `ours` is drawn at
  random per match from the six presets with `np.random.default_rng(seed)`. Not always the
  same: the opponent's numbers depend on what we do (they can only press us if we have the
  ball), and the manager will meet them while playing any tactic.
- Scenario `11_vs_11_stochastic`, `config={"ball_magnet": True}`, `TwoTeamEnv` default
  `ai_difficulty` (0.6 both sides; don't change it).
- Run a `Scout` on `env.sides[0].raw_list[0]` every step. Every 300 steps (non-overlapping
  windows), if `scout.valid()`, save one row: match id, seed, their style (label), our tactic,
  window index, the features.
- Save per match (e.g. one `.npz` or one JSON line per window in `windows.jsonl`) and resume:
  skip matches already saved, the way `manager/style_matrix.py` does.
- Parallel with `concurrent.futures.ProcessPoolExecutor` and the `spawn` context, as in
  `style_matrix.py`.

`fit`:
- Split by MATCH, not by window: the first 70% of matches of each style (by seed) train, the
  rest test. Never put windows of one match on both sides (section 3.2).
- Standardise features with the training mean and SD only.
- Classifiers, numpy only:
  1. nearest centroid (distance to each style's mean feature vector);
  2. multinomial logistic regression (softmax, L2, plain gradient descent or Newton; a few
     dozen lines).
- Report on the test set:
  - accuracy (6 classes), with an SE computed by match (cluster), not by window;
  - accuracy with `possession` and `wing_play` merged into one class (5 classes);
  - the 6 × 6 confusion matrix (rows = true style, columns = predicted);
  - per-feature: mean ± SE per style (a 14 × 6 table), so a human can see which numbers carry
    the signal;
  - the shuffled-label control: the same pipeline with training labels shuffled at random
    (by match); accuracy must land near 1/6 ≈ 17%.
  - accuracy by window index (0-9): is the first window, which includes kick-off, worse?
- Write everything to `runs/readability/REPORT.md` as tables.

### 2.4 `tests/test_scouting.py` (new)

Unit tests that need no game engine (build fake `raw` dicts with numpy):
- a fake opponent all standing at x = +40 m (their goal side) gives `their_height_*` ≈ 14.4;
  at x = 0 gives ≈ 54.4. Pins the sign.
- goalkeeper row excluded: moving only their keeper doesn't change any feature.
- `game_mode` ≠ 0 steps don't change any feature.
- a window with 0 owned steps for them doesn't crash (`features()` returns finite numbers;
  `valid()` says False if below the threshold).
- the class never reads anything but its argument: `Scout.update` signature takes one dict.

### 2.5 Decision rows

Don't edit `docs/DECISIONS.md` on your branch (it changes on the other machine every few hours
and would conflict). Write your rows in `docs/handoff/DECISIONS_scouting.md` in the same table
format (`| Date | Decision | Value | Evidence |`); they get merged into the main log.

---

## 3. Oversights to look for (read every one)

### 3.1 Label leakage: the opponent's style must never reach the features

The style is known to the code in several places, and any of them makes the test meaningless
(it would score near 100% by reading the answer):
- `env.sides[1]` (the opponent's side): its `sampler`, `plan_name`, `manager_part`,
  `formation`, its `raw_list` is fine in principle but don't use it; use only side 0's raw.
- `info[1]` and `info[0]["plan"]`, `duty_active`, `duty_target`, `duty_ok`.
- `obs[0]["actor"]`: its last 91 numbers per player are OUR instruction block; harmless for the
  opponent's label but useless and it couples you to our tactic. Don't use `obs` at all.
- Anything computed from the opponent's dials or presets table.

Checks you must run and report:
- the shuffled-label control near 17%;
- `grep -n "sides\[1\]\|plan\|sampler\|info" manager/scouting.py` returns nothing.

### 3.2 Leakage through the match

Windows from one match share the seed, the score, our tactic and the flow of play. If you split
windows at random, the classifier can learn "this match" instead of "this style" and score far
too high. Split by match (by seed). The SE must be by match too: 10 windows of one match are not
10 independent tests.

### 3.3 Our own tactic as a shortcut

If our side always played the same preset per style (e.g. a bug drawing `ours` from the style's
seed range), the classifier could read our tactic instead of theirs. `ours` is random per match;
in the report, show that `ours` is spread across all six presets within each style (a 6 × 6
count table).

### 3.4 Direction and units

- Their goal is at +54.4 m in our view; "their height" = 54.4 − x. The low_block vs high_press
  check in 2.2 must hold before you trust anything else.
- `ball_direction` is per 0.1 s; ×10 for m/s after the ×54.4 / ×83.6 scaling.
- The keeper is found by role (`right_team_roles == 0`), not by row number.

### 3.5 Restarts and kick-off

During restarts players stand in set positions that say nothing about style. Use open-play steps
only (`game_mode == 0`). A window is valid only if at least 50% of its steps are open play
(this threshold is a proposal; report how many windows it drops). The first window of each match
includes the kick-off; report accuracy by window index so we see whether it's worse.

### 3.6 Possession flicker

The engine reports "nobody" between a dribbler's touches. Raw `ball_owned_team` therefore
switches several times a second; pass counts and "who has the ball" go wrong. Use the
`Possession` memory class (1 s memory, `outfield/env/possession.py`) for team possession. For
passes, count an owner change from one of their players to another only when the new owner is
held for at least 0.3 s (3 steps) (proposal; say what you used).

### 3.7 Using the wrong game engine

Our engine fixes live in `upstream/`. If Python imports an old installed `gfootball`, the
right team's analog movement is dropped (the right team stands still) and both teams' AI is not
equalised (the left side wins by about 0.9 goals a match). Both happened here and produced
believable numbers.
- Always run with `PYTHONPATH=upstream:.` from the repository root.
- Check once: `python -c "import gfootball, os; print(os.path.dirname(gfootball.__file__))"`
  must print a path ending in `upstream/gfootball`.
- Smoke check (section 4, step 8): in a two-team match both teams must have the ball and move.

### 3.8 Mirror bias in the two-team setup

The left and right sides were not perfectly symmetric before today's fix (the team that doesn't
kick off started its striker on the wing). Your opponent is always the right side, so a leftover
bias affects all styles equally and doesn't create a false signal. Don't put the opponent on the
left for some styles and on the right for others.

### 3.9 Platform

The Linux build of the engine is deterministic but not bit-identical to macOS. Results from your
machine are fine for this job (data and test both come from your machine). Don't compare your
match results number-for-number with the other machine's.

### 3.10 The 30-second window is a choice, not a fact

300 steps is the proposal. If 6-class accuracy fails, also report 600 steps (60 s) before
concluding; the manager could look back further. Say it was tried second.

### 3.11 Don't tune on the test set

Choose features and classifier settings on the training matches only (e.g. a split inside the
training matches). Run the test set once with the final choice. If you change something after
seeing test accuracy, say so in the report and treat the number as optimistic.

### 3.12 Files you must not change

`manager/scripted_team.py`, `manager/style_matrix.py`, `manager/env.py`, anything in
`outfield/`, `upstream/`, `ppo/`, `grf_tools/`, `docs/DECISIONS.md`. They are being changed on
the other machine. If you think one of them has a bug, write it in your report; don't fix it.

### 3.13 Commits

No AI attribution lines in commit messages (no "Co-Authored-By: Claude", no "Generated with").
Commit to the `scouting` branch only; don't push to `ppo` or `master`.

---

## 4. Pass marks (fix them before running the test)

Proposed, the project owner's call (write the final values in `runs/readability/PREREGISTERED.md`
before running `fit`):
1. **Leakage control:** shuffled-label accuracy within 2 SE of 1/6.
2. **Readable:** 6-class test accuracy ≥ 80% from 30 s windows. Chance = 17%.
3. **Readable except the known pair:** if 1 fails, 5-class accuracy (possession + wing_play
   merged) ≥ 80%.

Outcome meanings:
- 2 passes: the manager can be given these features as they are.
- only 3 passes: the features work; the presets possession / wing_play need to play differently
  (that is a job on the other machine).
- both fail at 30 s and at 60 s: the manager can't read styles from these numbers; look at the
  per-feature table for which styles overlap, and report it.
- 1 fails: something leaks; nothing else in the report counts until it's fixed.

---

## 5. How to report back

`runs/readability/REPORT.md` with, in this order:
1. the three pass-mark results with 🟢 (met) / 🔴 (not met);
2. confusion matrix;
3. per-feature mean ± SE per style;
4. our-tactic × their-style count table (3.3);
5. accuracy by window index, and windows dropped by the open-play rule;
6. anything you changed from this brief and why.
Commit `manager/scouting.py`, `manager/readability.py`, `tests/test_scouting.py`,
`docs/handoff/DECISIONS_scouting.md`, and `runs/readability/REPORT.md` +
`PREREGISTERED.md` (force-add those two: `runs/` is git-ignored; don't commit the data).

---

## 6. What happens with your work afterwards (so the interface matters)

The other machine will build a manager environment on `TwoTeamEnv` where the opponent switches
style at random times, and give the manager `Scout.features()` as part of its input every
decision. So: same `Scout` interface as in 2.1, cheap to run every step, no extra dependencies.
