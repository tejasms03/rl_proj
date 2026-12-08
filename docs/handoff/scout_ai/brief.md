# Brief: the scout on the hard-AI team (for Aniketh, 2026-12-07)

## 0. The job in one paragraph

You already built the **scout** (`manager/scouting.py`, branch `scouting`): code that watches 30 s of
the opponent's play from our side's view and returns 14 numbers about how they play. It was aimed
at the old rule-based team, and its readability test was never run. The project has since moved
on: our team is now the **game's own AI** ("the hard AI", difficulty 0.95), with a **manager** that
switches its tactic every 10 s, and **Bernard's keeper v3** in goal. Your job: (1) point the scout
and its readability test at that setup and at the game AI's **7 styles**, (2) add a **danger-player
readout** (their 3 most involved attackers), (3) run the test on your machine and report. Done =
`runs/readability_ai/REPORT.md` with the pass marks scored, pushed on `scouting`. **A clear "the
styles can't be told apart" is a valid result**: it tells the manager not to rely on style labels.
Do **not** connect the scout to the manager; that waits for the manager's first version.

## 1. Background you need (and only that)

**Project.** Patched Google Research Football (GRF), 11 v 11, 0.1 s per step, 3,000 steps per
match. Repo `github.com/tejasms03/rl_proj`. Main branch for this work: `ppo`. Your branch: `scouting`.

**Why the scout matters now.** Results on `ppo` (all paired by seed, mean ± SE over matches):
- One style, `compact`, beats the plain hard AI by +0.81 ± 0.19 goals per match (16 matches) and
  the AI in all 7 styles by +0.32 ± 0.08 (128 matches) (`runs/gate/matches.jsonl` on the main
  machine; `runs/gate/summary.md` on `ppo`).
- Switching the whole team's style by score state never beat compact (pre-registered gate test,
  `runs/gate/summary.md`: sealed seeds −0.06 ± 0.08, FAIL).
- Earlier, picking our style by the opponent's style didn't beat one fixed style even with the
  style known exactly (`runs/style_counter/summary.md`: −0.03 ± 0.04, FAIL).

So a scout won't help pick a *team* style. It is needed for the next lever, **per-player orders**
(e.g. "a centre-back marks their most dangerous attacker"), being built in parallel on branch
`marking`. The manager has to see **who** their dangerous players are and **how** they attack.

**The setup you will use** (all on `ppo`, merge it into `scouting` first; the merge is clean,
checked 2026-12-07):
- `manager/ai_env.py`: `AIManagerEnv(scenario="11_vs_11_stochastic", seed=..., opponent=None)`.
  Our side (left) = game AI outfield at 0.95 + keeper `models/keeper_v3.pt` (KeeperNet).
  Opponent (right) = game AI at 0.95; `opponent="deep_block"` etc. fixes its style for the match.
  `env.reset(seed=s)`, then `env.step({"tactic": np.array([k])})` plays one 100-step window with our
  style index `k`; it calls `self._track(raw)` once per env step with **our** raw observation.
  `play_fixed(seed, policy, opponent=...)` plays a whole match.
- `manager/style_counter.py` `STYLES`: the 7 styles, as engine tactic overrides:
  `default` {}, `deep_block`, `compact`, `narrow`, `wide`, `press_low`, `press_high`.
  `manager/ai_env.py` `NAMES = list(STYLES)` (index order).
- Measured shapes when the RIGHT side plays a style (`runs/style_counter/summary.md`): defending
  width narrow 22.5 ± 0.1 m vs wide 45.6 ± 0.1 m; defending height (team mean, m from own goal)
  deep_block 36.2 ± 0.2 vs default 47.5 ± 0.5. Your features should reproduce these directions.
- `compact` and `deep_block` both sit deep (a quick check on 2026-12-07, 6 seeds, not in the repo:
  line height relative to the ball −4.1 m vs −4.6 m). Expect them to be confused.
- Our side plays **compact all match** in this test: that is what the manager plays (96-98% of its
  choices in training, 2026-12-07). The scout must work in the condition it will be used in.

**Your existing code** (branch `scouting`, your commits 0ffdd77, 53d8168, 0695835):
`manager/scouting.py` (`Scout`, `FEATURE_NAMES`, `WINDOW = 300`), `manager/readability.py`
(`record` / `fit`, nearest centroid + softmax regression, split by match, shuffled-label control,
`leak_check()`), `tests/test_scouting.py`, `runs/readability/PREREGISTERED.md` (6 scripted styles).

## 2. Exactly what to build

### 2.1 `manager/scouting.py` (extend, keep the existing interface)

Keep `Scout(window=300)`, `reset()`, `update(raw)`, `valid()`, `features()`, `FEATURE_NAMES`
unchanged (the manager will import them later: **this interface is pinned**). Add:

- `DANGER_K = 3`, `DANGER_NAMES = ("own_half_share", "mean_x_m", "space_m", "is_forward")`.
- In `update(raw)`: per step, for each opponent outfield player j (right_team rows with
  `right_team_roles != 0`, keep the **raw index** j): whether he owns the ball
  (`ball_owned_team == 1 and ball_owned_player == j`) while the ball is in **our** half
  (`ball x < 0`), his x in metres, and, when they have the ball, his distance to our nearest
  outfield player (left_team rows 1-10).
- `danger() -> (ids: int64[3], feats: float32[3, 4])`: over the window, rank their outfield players
  by steps owning the ball in our half (ties: higher mean x first). For the top 3:
  `own_half_share` = his steps / all their own-half-owning steps (0 if none), `mean_x_m` = his mean
  x in our frame (metres; our goal is at −54.4, so an attacker deep in our half is near −40; see 3.3), `space_m` = his mean distance to our
  nearest outfield player while they have the ball, `is_forward` = 1 if his role is AM (8) or CF (9),
  else 0. `ids` are raw right_team indices; −1 and zeros for rows when fewer than 3 players qualify.

### 2.2 `manager/readability_ai.py` (new; copy the fit logic from `readability.py`)

Leave `readability.py` as it is (it records the old scripted-team test). New file:

- `STYLES = tuple(manager.ai_env.NAMES)` (7). `PAIR = ("compact", "deep_block")` (the expected
  confusion, from 1). `SEED0 = 5001` (see 3.4: other seed ranges are taken).
- `record`: for each style, N matches (default 20): a subclass of `AIManagerEnv` whose `_track`
  calls `super()._track(raw)` then `self.scout.update(raw)`; `env = ScoutedEnv(seed=s, opponent=style)`,
  `env.reset(seed=s)`, `env.scout.reset()`, then step with `compact` until the match ends. Every
  `--window` env steps (count with `env.env.steps`), store one row: window index, `valid`, open
  share, `features()`, `danger()` (ids + feats). One JSON line per match in
  `runs/readability_ai/matches.jsonl`; reruns skip finished seeds (as `readability.record`).
- `fit`: as `readability.fit`, with chance 1/7, 7-class and 6-class (PAIR merged) accuracy, and the
  sign check changed to `their_height_def`: `deep_block` < `default`.
- `danger-report` (or a section of `fit`): the danger checks in 4.

Commands (your machine; bash, not zsh, for multi-argument lines):

```
PYTHONPATH=upstream:. python -m manager.readability_ai record --matches-per-style 20 --jobs <cores> --out runs/readability_ai
PYTHONPATH=upstream:. python -m manager.readability_ai fit --data runs/readability_ai
```

### 2.3 `tests/test_scouting.py` (extend)

Add tests for `danger()` with fake raw dicts (the file already builds fake raws): a player who owns
the ball in our half most is ranked first; the keeper is never ranked; fewer than 3 qualifying
players gives −1 rows; ball in their half counts for nothing.

### 2.4 `runs/readability_ai/PREREGISTERED.md` (new, before any match)

Copy section 4 of this brief with the date and your confirmation, commit it, then record.

## 3. Oversights to look for

### 3.1 The installed gfootball copy is used instead of the patched one (happened, 2026-12-03)
Without `PYTHONPATH=upstream:.` Python imports the installed (older) gfootball silently: no tactic
patch, so every opponent style plays the same and the test shows "unreadable" for the wrong reason.
**Check:** `PYTHONPATH=upstream:. python -c "import gfootball, inspect; print(gfootball.__file__)"`
must print a path inside your repo's `upstream/`. And `set_team_tactics` must exist:
`grep -n "def set_team_tactics" upstream/gfootball/env/football_env_core.py`.

### 3.2 The engine wasn't rebuilt after merging `ppo` (stale build)
The style dials, the shadow and oracle hooks are C++ changes. Old `.so` = styles silently ignored
or a crash on `set_team_tactic`. **Check:** after `./build.sh`, play one match per style
(step 6 of the plan) and confirm the shape numbers in 1 move: narrow vs wide width, deep_block vs
default height, in the right direction.

### 3.3 Coordinate frame and signs
Raw coordinates are in **our** frame: we attack +x, their goal is at x = +1 (54.4 m), ours at −1.
"Our half" = x < 0. `their_height_def` in the scout is `54.4 − x` (distance from **their** goal
line), so a deep team has a **small** value. **Check:** the sign check in `fit` (deep_block <
default) and the measured 36 vs 47.5 m in 1 should come out in that order.

### 3.4 Seed overlap with tests on the main machine
Seeds 1-128 (gate), 501-532 (manager progress), 1001-1128 (manager final test, must stay
untouched), 2001-2016 (offside), 3001-3064 (magnet) are used. The old `readability.py` uses
`SEED0 = 1001`: **do not reuse it**. Use 5001 up. **Check:** `grep -n SEED0 manager/readability_ai.py`.

### 3.5 Unequal team strength (happened, 2026-12-03)
GRF's defaults are left 1.0, right 0.6, and difficulty scales every player's stats. `AIManagerEnv`
sets 0.95 both. **Check:** keep the existing `assert` on equal difficulty in `record`
(read `env.env.config["left_team_difficulty"]` and `["right_team_difficulty"]`).

### 3.6 Leakage: the answer reaching the scout
The scout must see only our raw observation. `AIManagerEnv` holds the opponent's style in
`env.their` and `env.opponent`: never pass those to `Scout`. The existing `leak_check()` greps
`scouting.py` for `sides[1]|plan|sampler|info`; add `their|opponent|ai_env` to the pattern.
**Check:** the leak grep line in REPORT.md says "no matches", and the shuffled-label control passes.

### 3.7 Splitting by window instead of by match
The 10 windows of one match are not independent. Train/test split and SE are **by match** (your
code already does this; keep it). **Check:** `assert not train & test` stays; the REPORT gives
"n test matches".

### 3.8 Reading positions at the wrong moment (happened, 2026-12-07)
A measure on the main machine read the ball's position after a shot had already left the foot
and reported 94% of shots "behind our line", which was wrong. For the danger readout use the
**owner's** state on steps he owns the ball, not where the ball is after it moves. **Check:** the
unit test in 2.3 ("ball in their half counts for nothing").

### 3.9 Danger players who are just defenders on the ball
In our half their defenders rarely have the ball, but after a goal kick or a long recycle they
might. **Check:** report the role mix of danger #1 over all windows; if CB/LB/RB (roles 1-3) are
> 20% of #1, say so (that's a design problem, not a bug).

### 3.10 Empty windows and divide-by-zero
At kick-off, after goals and in long set pieces a window can have no open play or no ownership.
`valid()` already drops windows with < 50% open play; `danger()` must return −1 rows, not NaN or
a crash, when nobody owned the ball in our half. **Check:** the unit test, and REPORT counts of
dropped windows.

### 3.11 Changing the pass mark after seeing results
Section 4's numbers are the project owner's proposals. If you change any, write the change and the
time in `PREREGISTERED.md` **before** `fit`. **Check:** `git log` shows `PREREGISTERED.md`
committed before `matches.jsonl` exists.

### 3.12 Files not to touch, and conventions
Don't edit `manager/ai_env.py`, `manager/style_counter.py`, `docs/DECISIONS.md`, or anything under
`manager/` except the files named in 2. Put your decisions in `docs/handoff/scouting/DECISIONS.md`
(yours, already on `scouting`). Commit messages: **no** "Co-Authored-By" or "Generated with"
lines. Push only `scouting`; never push to `ppo`. Don't commit `matches.jsonl` (data).

### 3.13 zsh word splitting (happened, 2026-12-06)
On macOS zsh, a command stored in a variable isn't split into words and silently runs nothing.
Run multi-argument commands from a bash script or type them out.

## 4. Pass marks (proposals: the project owner's call, Tejas confirms)

Data: 7 styles × 20 matches = 140 matches, seeds 5001-5140, window 300 steps, split by match
(14 train / 6 test per style).

1. **Leakage control:** shuffled-label accuracy within 2 SE of 1/7 (14.3%). If this fails, nothing
   else counts.
2. **Readable:** 7-class test accuracy ≥ 70% (chance 14%).
3. **Readable except the known pair:** if 2 fails, 6-class (compact + deep_block merged) ≥ 70%.
   If 2 and 3 both fail, run once more with `--window 600` (`runs/readability_ai_600`), labelled
   second try.
4. **Danger readout, stable:** the same player is danger #1 in two consecutive valid windows in
   ≥ 60% of pairs (mean over test and train matches, SE across matches).
5. **Danger readout, attackers:** danger #1 is an AM or CF (roles 8-9) in ≥ 60% of valid windows.

What each outcome means:
- 1-2 or 1-3 pass: the scout's style guess can be shown to the manager.
- 2 and 3 fail: style labels aren't readable at 30 s; the manager gets the raw features only.
- 4-5 pass: the danger readout can drive per-player marking ("mark their #1").
- 4 or 5 fail: marking targets must be chosen another way (e.g. their most advanced player).

## 5. How to report back

1. `runs/readability_ai/REPORT.md` (from `fit`, plus by hand): pass marks table (🟢/🔴, mean ± SE,
   n test matches), confusion matrix, features per style, sign check, danger checks (4, 5, role
   mix), dropped windows, time per match on your machine, any change from this brief.
2. Commit on `scouting`: code, tests, `PREREGISTERED.md`, `REPORT.md`. **Not** `matches.jsonl`.
3. Push `scouting`. Post a 3-line summary in the group and a team-log `tried` entry (your own).

## 6. What happens with the work afterwards

The manager will import `Scout` (`update`, `valid`, `features`, `danger`, `FEATURE_NAMES`,
`DANGER_NAMES`) and append its outputs to the manager's observation, and per-player marking
options will be defined relative to `danger()` ("tight mark on their #1"). So **don't change those
names, shapes or orders** after the report; add new things only at the end.
