# Manager v1 (style switcher): brief for Aniketh

Written 2026-12-08 by Tejas's machine. Branch to start from: `origin/attack-run` at or after commit
`f48acf4` (it adds `manager/style_registry.py` and `manager/style_switch_check.py`).
Supersedes `docs/handoff/aniketh-levers/` (on hold; do not start anything from that folder).

**Read `docs/HANDOVER.md` §0 (11 hard rules) before anything. They override every other file.**
If two instructions conflict, stop and ask Tejas.

---

## 0. The job in one paragraph

Build and train a **manager**: a small policy that, **when something happens on the pitch** (a goal, a
shot against, the ball won or lost in a dangerous zone) or after 30 s of nothing, picks one of our team's
playstyles (`default`, `gegen`, `lowblock_cp`) for our side (left) in an 11 v 11 match played by the
game's own AI. It sees only what a coach could see in a real match (score, time, how the opponent has
been playing), not the opponent's settings. It is trained on the match result against opponents with
different on-ball habits and at different strength gaps. **Done** = (1) the style-switch check passes
on your machine; (2) a trained v1 and an evaluation on held-out seeds against always-gegen,
always-default, always-lowblock_cp and a random-choice control, reported with paired mean ± SE over
matches. **A clear negative result is a valid outcome**: if the manager cannot beat "always gegen",
that is what we need to know, with the reason (see §4).

## 1. Background you need (and only that)

**Project.** Patched Google Research Football (GRF), 11 v 11. Both teams are played by the game's AI;
we steer our team through C++ engine "setters" (press, high line, marking, offsets ...) that we added.
A **style** = a fixed set of setter calls. The demo opponent will be one human controlling one player
of the other team; so in simulation the opponent's team keeps its default shape and varies only in
**on-ball habits** (`set_on_ball_style("right", p, habit)` on all 10 outfield players).

**Files you touch (read them; every name below exists on `attack-run` f48acf4):**
- `manager/style_registry.py`: `STYLES = ("default", "gegen", "lowblock", "lowblock_cp")`,
  `apply_style(core, name, side="left", clear=True)`, `clear_style(core, side="left")`.
  `core = env._env.unwrapped` of an `outfield.env.OutfieldEnv` after `reset()`. **Owned by Tejas's
  side; you import it and never edit it.** If you need a change, write it in your report.
- `manager/style_switch_check.py`: the check you re-run in step 1.
- `manager/engine_styles.py`, function `play(style, seed, out)`: the reference whole-match loop
  (how to create the env, step it with the game AI playing slots 1-10, record a match trace).
  Copy its loop; don't change the file.
- `manager/style_gap_screen.py`, function `_run`: how a strength gap is set (it patches
  `OutfieldEnv.__init__` so `config` carries `left_team_difficulty` / `right_team_difficulty`).
- `manager/habit_check.py`, function `habit_measures(d, side=1)`: opponent signals from a trace
  (`carry_per_spell_m`, `passes_per_spell`, `quick_fwd_share`, `through_passes`, `crosses`).
- `manager/probe_report.py`, function `frame(xy, side)`: raw coordinates → metres in a side's frame.

**Why this job exists (measured, spare-seed screens, paired by seed, mean ± SE over matches):**

Equal strength (both 0.95), 24 seeds per habit, `runs/style_habit_screen/matches.jsonl`:

| their habit | points/match gegen | points/match lowblock | lowblock − gegen points | lowblock − gegen xG against (want ↓) |
|---|---|---|---|---|
| short_passer | 1.96 | 2.17 | +0.21 ± 0.32 | −0.20 ± 0.10 |
| long_baller | 1.88 | 2.29 | +0.42 ± 0.37 | −0.24 ± 0.10 |
| dribbler | 2.12 | 1.75 | −0.38 ± 0.33 | −0.16 ± 0.08 |
| quick_counter | 2.00 | 1.42 | −0.58 ± 0.29 | −0.13 ± 0.11 |
| through_ball | 2.29 | 2.08 | −0.21 ± 0.32 | −0.08 ± 0.09 |

(Points: win 3, draw 1, loss 0.) So the best style leans by opponent habit: low block against long
balls and short passing, gegen against dribbling, quick counters and through balls. That is the
choice the manager has to learn to make from what it sees.

By strength gap (dribbler, quick counter, through ball pooled, n = 72 matches each;
`runs/style_gap_screen/`, `runs/style_habit_screen/`, `runs/lb_counterpress_screen/`):

| strength (ours v theirs) | style | net xG (for − against) | win / draw / loss |
|---|---|---|---|
| weaker 0.5 v 0.95 | gegen | +0.28 ± 0.10 | 38% / 26% / 36% |
| weaker | lowblock_cp | −0.05 ± 0.05 | 18% / 61% / 21% |
| weaker | default | −0.65 ± 0.09 | 7% / 38% / 56% |
| equal 0.95 v 0.95 | gegen | +1.05 ± 0.10 | 61% / 31% / 8% |
| equal | lowblock_cp | +0.67 ± 0.08 | 58% / 35% / 7% |
| stronger 0.95 v 0.5 | gegen | +1.58 ± 0.09 | 86% / 10% / 4% |
| stronger | lowblock (no cp) | +1.27 ± 0.07 | 74% / 25% / 1% |

Low block loses least; gegen creates most. Holding a lead or a draw is low block's job; chasing a
game is gegen's. A manager that knows the score and time can use both.

**Style-switch check, Tejas's machine (2026-12-08, engine pin `ops/local/engine_habit5`):** kick-off
via the registry identical to the saved screen match (gegen, lowblock); 12 of 12 mid-match switches
identical to a fresh environment given only the new style; control (switch without clearing)
differs. Output: `ALL PASS`.

## 2. Exactly what to build

Branch: `manager-v1` from `origin/attack-run` (≥ f48acf4). Everything you write goes under
`manager/v1/` (new folder) and `runs/manager_v1/` (outputs, not committed except summaries).

**2.1 `manager/v1/env.py`: class `ManagerEnv`**
- `ManagerEnv(seed: int, theirs: str, gap: str, min_gap: int = 50, max_gap: int = 300)`
  (steps; 10 steps = 1 s of match time).
  `theirs` ∈ `("short_passer", "long_baller", "dribbler", "quick_counter", "through_ball")`;
  `gap` ∈ `{"weaker": (0.5, 0.95), "equal": (0.95, 0.95), "stronger": (0.95, 0.5)}` = (ours, theirs)
  difficulty, both set explicitly in `config`.
- `reset() -> obs`: create `OutfieldEnv("11_vs_11_stochastic", seed=seed, sampler=None,
  ai_slots=range(1, 11), config=cfg)`, `reset(seed=seed)`, then **assert**
  `core._config["left_team_difficulty"], core._config["right_team_difficulty"] == gap values`, set
  the habit on their slots 1-10, and apply the starting style `default` with `apply_style`.
- `step(choice: int) -> (obs, reward, done, info)`: `choice` indexes `CHOICES = ("default", "gegen",
  "lowblock_cp")`. If it differs from the current style, `apply_style(core, CHOICES[choice])`. Then
  play engine steps exactly as `engine_styles.play` does (zero actions; slots 1-10 played by the
  game AI), recording the same trace arrays, **until the next decision point**:
  - **events** (any of): a goal (either side, from `raw["score"]`); a shot against (detect it as
    `engine_styles.play` does with `grf_tools.matchstats._is_shot`); the ball changes team in open
    play (`game_mode == 0`) with the ball in our third or theirs (`probe_report.frame` x < 35 m or
    > 70 m in our frame);
  - an event only counts if at least `min_gap` steps (5 s) passed since the last decision; if none
    happens, decide after `max_gap` steps (30 s); the match end ends the window.
  This is the event-triggered design agreed for the manager. The existing `manager/env.py` does the
  same with restarts (`MIN_GAP`, `WINDOW`, `info["dt"]`): read it and reuse its shape, but don't
  import it (it drives a different action space). `reward = 0` until the match ends; at the
  end `reward = points(goal difference)` (proposal, §4). A match is 3000 steps → between 10 and 60 decisions.
- `obs` (float32 vector; proposal, you may add features **only from the list's sources**):
  goal difference clipped to ±3; time fraction `steps / 3000`; current style one-hot (3); for the
  opponent, over the last 1000 steps of the trace: `habit_measures(trace, side=1)`'s
  `carry_per_spell_m`, `passes_per_spell`, `quick_fwd_share` (NaN → 0), `through_passes`; our and
  their possession share and shots so far. **Never** the habit name, the gap, the seed or the
  difficulty values (§3.3).
- `info`: `{"style": name, "steps": int, "score": (ours, theirs), "dt": steps since the last
  decision, "trigger": "goal_for" | "goal_against" | "shot_against" | "won_their3" |
  "won_our3" | "lost_their3" | "lost_our3" | "timeout" | "end"}`. The trainer must discount by
  `gamma ** dt` (gamma per step), because windows have different lengths. No switch cost in v1
  (proposal): we first look at switches per match.

**2.2 `manager/v1/train.py`**: PPO (or REINFORCE with a baseline) on a small MLP over `ManagerEnv`.
Your choice of algorithm; requirements: one `ManagerEnv` per process (see §3.6); at most 6
processes, `nice -n 19`; episodes rotate habit × gap evenly; checkpoint every update to
`runs/manager_v1/<run>/`; resume from the last checkpoint. Log per update: mean points, share of each
style chosen, switches per match, decisions per match by trigger, policy entropy.

**2.3 `manager/v1/eval.py`**: plays fixed arms on a seed list, writes `matches.jsonl` (seed, theirs,
gap, arm, goals for/against, points, styles chosen) and `summary.md`. Arms: `manager` (greedy),
`always_default`, `always_gegen`, `always_lowblock_cp`, `random_choice` (uniform each decision).
Paired by (seed, theirs, gap).

**Seeds (yours only):** training 15001-15799; evaluation during training 15800-15899; counted test
15900-15999 (reserved: used only after its pass mark is frozen). **Never** 9001-9256 (the final
manager test, pre-registered) or any range in `docs/handoff/moment-policies/` or
`runs/*/PREREGISTERED.md`.

**Time (an estimate from Tejas's machine: 288 whole matches took ~45 min on 6 processes, ~56 s of
one core per match).** 1000 training matches ≈ 2.6 h on 6 processes. Measure on your machine with
the first 6 matches and write the measured number in your report.

## 3. Oversights to look for

### 3.1 Leftover settings after a switch (checked on Tejas's machine; re-check on yours)
Setters stay on until switched off, and **they are not part of `get_state` / `set_state`**. A
leftover press or offset would quietly change every match after a switch; numbers would still look
fine. `apply_style` clears everything first.
Check: `PYTHONPATH=<your engine>:upstream:. nice -n 19 python -m manager.style_switch_check` → last
line `ALL PASS` (14 PASS lines + a CONTROL line saying "differs"). If CONTROL says "identical", the
check is blind: stop and report. Never call `apply_style(..., clear=False)` in your code.

### 3.2 Difficulty not applied (happened)
GRF's defaults are unequal (left 1.0, right 0.6) and difficulty scales every player's stats. In the
gap screen the config had to be patched into `OutfieldEnv.__init__`; `env._env` is `None` until
`reset()`, so checking before reset crashes or checks nothing. Check: the assert in §2.1, after
`reset()`; plus in your report, the mean goal difference of `always_gegen` by gap must order
stronger > equal > weaker (Tejas's numbers: +1.64, +1.01, +0.14).

### 3.3 Leakage: the manager sees something a coach can't
Against a human there is no habit label and no known difficulty. If `obs` carries the habit name,
the gap, the seed, or anything computed from the config, the manager will look great in simulation
and fail in the demo. Check: `grep -n "theirs\|gap\|difficulty\|seed" manager/v1/env.py` and confirm
none feeds `obs`; and the shuffled-observation control in §4 must lose its edge.

### 3.4 Wrong engine imported (happened)
Without `PYTHONPATH=<engine>:upstream:.` the older installed gfootball is used silently (no setters
→ `AttributeError`, or worse, an old build without the newest setters). Build the engine from
`attack-run` and pin it (copy `libgame` into a folder of your own, as `ops/local/engine_habit5`
does on Tejas's machine; that folder is not in git). Check: `python -m manager.style_switch_check`
passes with your pin, and `python -c "import gfootball, sys; print(gfootball.__file__)"` with the
same PYTHONPATH prints a path inside `upstream/`.

### 3.5 SE over the wrong unit
10-60 decisions per match are not that many samples. Means and SE are over **matches**, paired by
(seed, habit, gap). Check: `n` in every table equals the number of matches, never decisions.

### 3.6 Two games in one process
One game engine per process: a second game in the same process silently keeps the first one's
settings. `apply_style` at reset covers the setters we know, but use one environment per process
(a `multiprocessing` pool with `spawn`, as `manager/style_gap_screen.py` does) and create the env
fresh for each match.

### 3.7 The policy collapses to one style
A manager that always picks gegen is "always_gegen" with extra steps. It can look like learning
(points go up early as random switching stops). Check per update: share of each style and switches
per match; if one style > 95% for 20 updates, report it as a finding, don't tune it away silently.

### 3.7b Windows of different length
Event-triggered windows last 5-30 s. Discounting per decision instead of per step makes a 30 s window
count like a 5 s one, and the policy learns to prefer whatever triggers more decisions. Check: returns
use `gamma ** info["dt"]`; a policy that always picks one style gives the same mean return computed
per step or per window (up to the discount).
A trigger that never fires is a bug that shows no error: check the trigger counts in the log (each
type > 0 over 20 matches; Tejas's screens have ~5-12 regains per match in each third,
`runs/attack_chain/zones.md`).

### 3.8 Tuning on the test seeds
Choose features, reward and hyperparameters on 15001-15899 only. 15900-15999 are touched once,
after the pass mark is written, dated, hashed (`shasum -a 256`) and committed.

### 3.9 Old rows without new keys (happened)
A night run crashed (`KeyError: 'crosses'`) because old `matches.jsonl` rows lacked a key added
later. Compute measures from the saved traces, or default missing keys explicitly.

### 3.10 Files and rules
- Never edit `manager/style_registry.py`, `manager/engine_styles.py`, the engine, any
  `PREREGISTERED.md`, `docs/DECISIONS.md`, or anything outside `manager/v1/`, `runs/manager_v1/`,
  `docs/manager_v1/`.
- `crosser` is not an opponent habit yet (no measurable signature); don't use it.
- Commits: no "Co-Authored-By" or "Generated with" lines. Branch `manager-v1` only.
- No team-log entries; report to Tejas.

## 4. Pass marks (all values are proposals: Tejas's call, frozen before the counted test)

**P0 (blocker, before any training):** `manager.style_switch_check` prints `ALL PASS` on your
machine.

**Counted test (seeds 15900-15999, 5 habits × 3 gaps rotated, paired per (seed, habit, gap)):**
- **P1 primary:** points per match, `manager − always_gegen` > 2 SE.
- **P2:** points per match, `manager − random_choice` > 2 SE.
- **P3 (no harm):** goals against per match, `manager − always_gegen` not > +2 SE.
- **Control that must fail:** a manager trained with its observation shuffled across matches
  (same features, wrong match) must **not** pass P1. If it does, the gain comes from somewhere other
  than reading the match (leak or bug).

**What the outcomes mean:** P1 passes → the manager adds value; it becomes the base for v2 (add-ons
as extra choices). P1 fails, P2 passes → it learned something but not more than always-gegen: report
which situations it switches in and what that cost. Both fail → report it; the style set or the
signals are too weak, and we decide together.

## 5. How to report back

`docs/manager_v1/REPORT.md` on branch `manager-v1`, sections in order:
1. Assumptions.
2. P0 output (paste the 16 lines).
3. Engine pin and machine (OS, CPU), measured seconds per match.
4. Training curves (mean points, style shares, switches per match, decisions by trigger, entropy) as a table every 10
   updates.
5. Evaluation tables: arms × habit × gap, points / xG for / xG against with "(want ↑/↓)" in the
   header, paired mean ± SE over matches with n, 🟢/🔴 beyond 2 SE, ↗🟢?/↘🔴? leaning, ⚪ under 0.5 SE.
6. When it switches: style chosen vs score and time (a table).
7. What broke and why (never "no effect": name the link and cause).
8. What is next.
Commit code, `summary.md` files and the report. Not traces (`.npz`), checkpoints (`.pt`) or `runs/`
data otherwise. Push `manager-v1` and tell Tejas.

## 6. What happens with the work afterwards

- `style_registry.py`'s interface (`STYLES`, `apply_style`, `clear_style`) stays fixed. Tejas's side
  may change what a style does (e.g. low block after its counted test) or add styles/add-ons; your
  code must take choices from a list, not hard-code setter calls, so retraining is the only change.
- v2 adds per-player add-ons (double-team, marking the runner, second balls) as choices once they pass
  their screens.
- The final manager test (seeds 9001-9256) is pre-registered; your counted test must not use those
  seeds, and your manager is one of its candidates.
