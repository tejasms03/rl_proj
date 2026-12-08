# Brief: keeper sweep + 1v1 rush test (for Bernard's machine)

## 0. The job in one paragraph

Run one ready-made test and push the result. The question: **if a hand-written rule makes keeper
v3 sweep loose balls in behind and rush a striker who is through 1v1, do we concede fewer goals,
and does a high-line style then beat `compact`?** The same test also plays the game's own AI keeper
in goal (the "engine" arm), to see whether an engine-side keeper does the job better than our
rule. The rule sits on top of keeper v3; v3 still does
everything else (positioning, saves, distribution). No code to write. A FAIL ("no fewer goals" or
"compact still best") is a valid, useful result: it tells the manager the keeper isn't why compact
wins.

## 1. Background you need (and only that)

- Patched Google Research Football (GRF), 11 v 11, 0.1 s per step, 3,000 steps per match.
- Both teams are the game's built-in AI at level 0.95; our keeper is your network
  (`models/keeper_v3.pt`, in git, loaded by `manager/ai_env.py` `KEEPER`).
- **Styles**: 7 team-wide presets in `manager/style_counter.py` `STYLES` (default, deep_block,
  compact, narrow, wide, press_low, press_high). `compact` has won every test so far (e.g. +0.32 ±
  0.08 GD vs mixed opponents, 128 matches; strength-gap tests FAIL, `runs/strength_gap/summary.md`).
- One suspicion: high-line styles leave space behind and v3 doesn't come off his line, so they
  get punished for the keeper, not the style. Engine facts behind the rule: the game's own AI
  keeper only rushes 1v1s and its run-to-ball code is switched off (`goalie_default.cpp` ~175), so
  it can't be borrowed for sweeping.
- **Sweep alone was already tested** on the main Mac (`runs/sweep/summary.md`, 448 matches,
  seeds 8001-8032): goals against −0.09 per match for nearly every style (noise, SE about 0.1-0.2),
  no style worse, keeper swept 1-4 times a match, and compact still best (deep_block −0.22,
  narrow −0.31, default −0.62 vs compact). Reading: goals in behind come after their striker
  already has the ball, i.e. the 1v1, which the sweep left alone. Hence the rush.
- The rule (`manager/sweep.py`, constants at the top):
  - `sweep_target(raw)`: loose ball, below `HIGH_M` = 2 m, its predicted path goes behind our
    deepest outfield player, within `MAX_OUT_M` = 35 m of our goal line, and the keeper gets there
    ≥ `MARGIN_S` = 0.3 s before their nearest player (sprint `SPRINT` = 8 m/s, engine
    `sprintVelocity`; `START_S` = 0.3 s start-up). He sprints to it and clears with a long pass.
  - `rush_target(raw)`: their player has the ball in our half, within `RUSH_MAX_M` = 25 m of our
    goal line, and none of our outfield players is closer to our goal. The keeper sprints at where
    the carrier will be `RUSH_LEAD_S` = 0.3 s ahead and hands back to v3 within `RUSH_STOP_M` = 1.5 m.
  - `SweepEnv(AIManagerEnv)` overrides `_keeper_actions`: v3's action unless a target exists.

- **Engine side:** the game's AI keeper already comes out at a striker who is through ("come out,
  brave keeper!", `goalie_default.cpp` ~110). Its run-to-ball code (~170) is commented out and calls
  `CalculateBestAchievableTarget`, which doesn't exist anywhere in the engine, so re-enabling it is
  new C++ work. The engine arm tests the keeper the engine has today; if it beats v3 + rule, an
  engine fix is worth building.
- Engine arm implementation: `manager/sweep_full.py` `_play_engine` adds slot 0 to
  `env.env.adapter.ai_slots`, so the game's AI plays our keeper every step (the same hand-off that
  let the AI keeper save 20/20 in your engine tests).

## 2. Exactly what to run

- Code: `manager/sweep_full.py` (imports the rule from `manager/sweep.py`). Do not edit either.
- Pre-registration (fixed before any match): `runs/sweep_full/PREREGISTERED.md`; hashes in
  `runs/sweep_full/frozen.sha256`.
- Main: 7 styles × seeds 8001-8032 × 3 arms {"off" keeper v3 alone, "rule" v3 + sweep + rush,
  "engine" the game's AI keeper} = 672 matches, all on your machine so the pairs are clean. Our style is fixed all match; opponent style from the seed.
- Commands (repo root, branch `sweep_rush`):
  - `PYTHONPATH=upstream:. python -m manager.sweep_full play --jobs <cores>` (plays, then writes the
    summary)
  - only if Q2 passes: `PYTHONPATH=upstream:. python -m manager.sweep_full sealed --jobs <cores>`
    (seeds 8101-8132, 672 more)
  - `report` / `sealed_report` rewrite a summary from the data without playing.
- Output: `runs/sweep_full/matches.jsonl` (one line per match: `seed, style, rush, engine, gd, against,
  behind_shots, behind_goals, sweeps, rushes, ...`), `runs/sweep_full/summary.md` (table + Q1-Q4
  verdict lines at the bottom).
- **Resuming**: a rerun skips matches already in `matches.jsonl`.
- Time: the main Mac played a 448-match test in about 70 min on 4 cores (measured from file
  times), so 672 is about 105 min on 4 cores (an estimate). One engine-arm match took 26 s on one
  core here (measured). Yours is an estimate until the first `16/672` line.

## 3. Oversights to look for

### 3.1 The old installed gfootball is imported (happened, 2026-12-03)
Without `PYTHONPATH=upstream:.` Python silently imports an older gfootball: styles don't apply,
numbers look believable and mean nothing. **Check:** `PYTHONPATH=upstream:. python -c "import
gfootball; print(gfootball.__file__)"` ends in `upstream/gfootball/__init__.py` inside your clone.

### 3.2 Stale engine build
After checking out the branch run `./build.sh`, or the style/tactics patch may be missing.
**Check:** it ends with `Installed into .../envs/grf (Python 3.10)`.

### 3.3 Rule never fires (quiet: both arms identical, "no effect")
If the frame or the keeper index were wrong, the rule would never trigger and Q1 would read as a
clean FAIL. **Check:** in `summary.md`, `sweeps/match` should be about 1-4 and `rushes/match`
above 0 for every style. On the main Mac one smoke match had 2 rushes + 4 sweeps. If rushes are 0
everywhere, stop and report: that's a bug, not a result. For the engine arm, `sweeps`/`rushes` are 0 by
design (our rule is off).

### 3.4 Wrong keeper loaded
`ai_env.py` loads `models/keeper_v3.pt` from the repo. Don't swap in v4/v4b or a local copy.
**Check:** `git status models/` shows nothing changed; `shasum models/keeper_v3.pt` matches the
committed file (`git diff --stat` empty).

### 3.5 Editing after seeing results
The constants (35 m, 25 m, 0.3 s, ...) and the pass marks are frozen. If you think a constant is
wrong (you know this keeper best, so that's valuable), write it in the report as a proposal; don't
change and rerun. **Check:** `shasum -a 256 -c runs/sweep_full/frozen.sha256` passes before you
commit the summary.

### 3.6 SE over the wrong unit
SE is over the 32 seeds (matches), paired by seed. Don't recompute it over steps or pool styles.

### 3.7 Machines differ
GRF isn't guaranteed to play a seed identically on two machines. That's why both arms run on
yours. Don't compare your "on" arm with the main Mac's "off" arm.

### 3.8 Committing data
Commit only `summary.md` (and `sealed_summary.md` if run). `runs/` is git-ignored; use
`git add -f` for those files only, never `matches.jsonl`. No attribution lines in commit messages.

### 3.9 Cores
`--jobs` = your free cores. One match per core; more jobs than cores just slows every match.

## 4. Pass marks (fixed 2026-12-08, Tejas's call)

- **Q1 (does it help?)**: goals against, on − off, paired. PASS = lower by > 2 SE for at least one
  style AND no style higher by > 2 SE.
- **Q2 (does it change the answer?)**: with the rule on, each style's GD − compact's GD, paired.
  PASS = some style beats compact by > 2 SE, then confirmed on sealed seeds 8101-8132.
- **Q3 / Q4**: the same two questions for the engine arm (game's AI keeper) in place of the rule.
- Built-in control: the off arm is your keeper alone; `sweeps/rushes = 0` there by construction.
- Meaning: Q1 PASS → the rule goes in as part of our keeper for high-line tests. Q2 PASS (sealed)
  → the manager has a real reason to pick a high line. Both FAIL → the keeper isn't why compact
  wins; we stop working on sweeping. Q3 PASS and Q1 FAIL → the engine keeper covers what our rule
can't; next step would be an engine fix or handing the keeper to the engine in those moments.

## 5. How to report back

1. `runs/sweep_full/summary.md` as written by the script (don't hand-edit the table).
2. Append a short "Notes" section: time per match on your machine, any warnings, and your read as
   the keeper's owner (situations the rule gets wrong, constants you'd change, as proposals).
3. `git add -f runs/sweep_full/summary.md && git commit -m "Sweep + rush test: result" && git push
   origin sweep_rush`.

## 6. What happens afterwards

The main Mac reads `summary.md`. If Q1 passes, `manager/sweep.py`'s rule may wrap keeper v3 in
manager training for high-line styles; v3 itself stays the keeper of record. So `sweep.py`'s
function names and constants must not drift on your branch.
