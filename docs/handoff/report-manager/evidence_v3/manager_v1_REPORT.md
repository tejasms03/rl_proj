# Manager v1 (style switcher): report

**Verdict: manager v1 collapses to gegen.** Trained 100 updates (3000 matches), its greedy choice is
gegen at every decision (1881 of 1881 on screen seeds 15800-15899, at checkpoints 50 and 100), so it plays exactly always_gegen: manager − always_gegen points
+0.00 ± 0.00 (n = 100 matches). Its style probabilities do not change with score, time, strength
gap or opponent habit: it learned only the average ranking gegen > lowblock_cp > default. The
counted test (15900-15999) was not run (plan: skip it when the policy collapses).

*Branch `manager-v1` from `origin/attack-run` 614a181, merged with 2e03bd5. Written 2026-12-09.*

## 1. Assumptions

- Engine pin: `ops/local/engine_mv1` (symlinks + copied `libgame.dylib`), inside this clone
  (`~/projects/rl_mv1`, a git worktree of `~/projects/rl_project`), as `plan.md` step 4 says.
  HANDOVER §0 rule 6 names `~/projects/rl_marking/ops/local/`, which does not exist on this Mac; the
  plan's path was used. Flagged as a conflict for Tejas (rule 3).
- P0 first run with the plan's fallback (SWITCH + CONTROL; kick-off traces not in git); completed
  on 2026-12-09 with locally regenerated kick-off references (§2).

- Decisions are event-triggered (brief at 2e03bd5): goal either side, shot against, ball won/lost
  in open play in our third (x < 35 m) or theirs (x > 70 m), each at least 5 s after the last
  decision; else after 30 s. A turnover is a change of the last team holding the ball with
  `game_mode == 0`, the last holder reset at every restart (as `manager/habit_check.py`).
- Discount: the only reward is match points at full time, so a decision at step s gets
  `gamma ** (end − s) × points`, gamma per env step = 0.9997 (0.41 over a whole match; a proposal,
  chosen so that first-half decisions still get a usable signal). Per step, not per decision (§3.7b).
- A first run with fixed 10 s decisions (the earlier brief) was stopped at update 2 when the brief
  changed; its folder is kept as `runs/manager_v1/_old_fixed10s` and not used.

## 2. P0: style-switch check (2026-12-08, this Mac)

`PYTHONPATH=ops/local/engine_mv1:upstream:. nice -n 19 $PY -c "import manager.style_switch_check as c; print(c.switch(), c.control())"`

```
SWITCH default -> gegen: PASS identical
SWITCH default -> lowblock: PASS identical
SWITCH default -> lowblock_cp: PASS identical
SWITCH gegen -> default: PASS identical
SWITCH gegen -> lowblock: PASS identical
SWITCH gegen -> lowblock_cp: PASS identical
SWITCH lowblock -> default: PASS identical
SWITCH lowblock -> gegen: PASS identical
SWITCH lowblock -> lowblock_cp: PASS identical
SWITCH lowblock_cp -> default: PASS identical
SWITCH lowblock_cp -> gegen: PASS identical
SWITCH lowblock_cp -> lowblock: PASS identical
CONTROL gegen -> lowblock without clearing: PASS (differs, the check can see leftovers)
True True
```

**P0: PASS** (12 of 12 switches identical to a fresh environment; control differs).

Full check including KICK-OFF (2026-12-09). Tejas's reference traces were not on `attack-run`
(e878303), so they were regenerated on this Mac with the old screen code
(`manager.low_block_test._run((11101, style, "dribbler"))`, one process each), then
`PYTHONPATH=ops/local/engine_mv1:upstream:. nice -n 19 $PY -m manager.style_switch_check`:

```
KICK-OFF gegen: PASS identical
KICK-OFF lowblock: PASS identical
SWITCH default -> gegen: PASS identical
SWITCH default -> lowblock: PASS identical
SWITCH default -> lowblock_cp: PASS identical
SWITCH gegen -> default: PASS identical
SWITCH gegen -> lowblock: PASS identical
SWITCH gegen -> lowblock_cp: PASS identical
SWITCH lowblock -> default: PASS identical
SWITCH lowblock -> gegen: PASS identical
SWITCH lowblock -> lowblock_cp: PASS identical
SWITCH lowblock_cp -> default: PASS identical
SWITCH lowblock_cp -> gegen: PASS identical
SWITCH lowblock_cp -> lowblock: PASS identical
CONTROL gegen -> lowblock without clearing: PASS (differs, the check can see leftovers)
ALL PASS
```

**P0: ALL PASS.** Caveat: the kick-off reference comes from this Mac's engine, not from Tejas's
saved screen, so it shows the registry reproduces the old screen code here (same engine both sides),
not that this engine matches his.

## 3. Engine pin, machine, speed

- Engine: `ops/local/engine_mv1` (built from `attack-run` 614a181 with `./build.sh`, 2026-12-08).
- Machine: Aniketh's MacBook (Apple M1, macOS, arm64).
- Measured (`manager/v1/check.py gap`, 18 matches on 6 processes, nice 19): **13 s of one process per
  match; 2.1 s per match wall-clock on 6 processes** (Tejas's estimate was ~56 s per match). 1000
  matches ≈ 35 min.
- Difficulty sanity (screen, seeds 15801-15806, habit dribbler, always_gegen; goal difference mean ±
  SE, n = 6 matches each): weaker −0.17 ± 0.17, equal +0.17 ± 0.48, stronger +2.50 ± 0.34.
  **Order stronger > equal > weaker: PASS** (`runs/manager_v1/checks/gap_matches.jsonl`).
- Smoke (event-triggered env, seed 15001, dribbler, equal, always gegen): SMOKE PASS, windows 5-30 s,
  last window ends on `end`. Trigger check (20 matches, always_default, equal): every trigger type
  fires; 18.4 decisions per match (14-24); TRIGGERS PASS (`manager/v1/check.py`).

## 4. Training curves (run `v1b`, 30 matches per update, seeds 15001-15799; `runs/manager_v1/v1b/log.jsonl`)

Mean over each block of 10 updates (style shares are of sampled decisions during training).

| updates | matches | mean points (want ↑) | default | gegen | lowblock_cp | decisions / match | switches / match | entropy |
|---|---|---|---|---|---|---|---|---|
| 1-10 | 300 | 1.70 | 29% | 39% | 33% | 17.7 | 11.1 | 1.09 |
| 11-20 | 300 | 1.82 | 28% | 46% | 26% | 17.7 | 10.9 | 1.06 |
| 21-30 | 300 | 1.74 | 27% | 47% | 25% | 17.8 | 10.9 | 1.06 |
| 31-40 | 300 | 1.84 | 25% | 51% | 25% | 17.7 | 10.4 | 1.03 |
| 41-50 | 300 | 1.84 | 23% | 53% | 24% | 17.9 | 10.4 | 1.02 |
| 51-60 | 300 | 1.87 | 22% | 53% | 25% | 17.9 | 10.1 | 1.01 |
| 61-70 | 300 | 1.90 | 14% | 68% | 18% | 17.8 | 8.0 | 0.85 |
| 71-80 | 300 | 1.83 | 9% | 80% | 11% | 18.1 | 5.6 | 0.63 |
| 81-90 | 300 | 1.82 | 5% | 88% | 6% | 18.5 | 3.6 | 0.43 |
| 91-100 | 300 | 1.96 | 5% | 86% | 10% | 18.5 | 4.4 | 0.50 |

Decisions per match by trigger (mean over all 100 updates): goal_for 0.8, goal_against 0.0, shot_against 0.9, won_their3 2.6, won_our3 2.6, lost_their3 5.5, lost_our3 1.0, timeout 3.4, end 1.0.
No style above 95% of sampled decisions in any update (largest: gegen ~88%), but the greedy policy
is gegen everywhere (§5).

Shuffled-observation control (`v1b_shuffled`, same settings, observation from another match):

| updates | matches | mean points (want ↑) | default | gegen | lowblock_cp | decisions / match | switches / match | entropy |
|---|---|---|---|---|---|---|---|---|
| 1-10 | 300 | 1.77 | 28% | 38% | 34% | 17.5 | 10.9 | 1.09 |
| 11-20 | 300 | 1.75 | 27% | 47% | 26% | 17.8 | 10.7 | 1.06 |
| 21-30 | 300 | 1.84 | 26% | 44% | 29% | 17.8 | 10.8 | 1.07 |
| 31-40 | 300 | 1.78 | 23% | 50% | 28% | 17.6 | 10.3 | 1.04 |
| 41-50 | 300 | 1.90 | 21% | 57% | 22% | 18.0 | 9.9 | 0.98 |
| 51-60 | 300 | 1.81 | 20% | 54% | 26% | 17.9 | 9.9 | 0.99 |
| 61-70 | 300 | 1.82 | 13% | 63% | 24% | 17.6 | 8.6 | 0.89 |
| 71-80 | 300 | 1.82 | 10% | 68% | 22% | 17.8 | 8.0 | 0.83 |
| 81-90 | 300 | 1.88 | 8% | 74% | 18% | 18.1 | 6.8 | 0.70 |
| 91-100 | 300 | 2.01 | 6% | 78% | 16% | 18.3 | 6.3 | 0.67 |

## 5. Evaluation, screen seeds 15800-15899 (checkpoint 50; `runs/manager_v1/eval_v1b_0050/summary.md`)


### Per arm (mean ± SE, n = matches)

| arm | n | points (want ↑) | goal_diff (want ↑) | goals_against (want ↓) | xg_for (want ↑) | xg_against (want ↓) | net_xg (want ↑) |
|---|---|---|---|---|---|---|---|
| manager | 100 | 1.86 ± 0.12 | 0.76 ± 0.15 | 0.42 ± 0.08 | 1.30 ± 0.08 | 0.43 ± 0.05 | 0.87 ± 0.11 |
| always_default | 100 | 1.45 ± 0.13 | 0.06 ± 0.15 | 0.78 ± 0.10 | 0.89 ± 0.07 | 0.78 ± 0.06 | 0.11 ± 0.10 |
| always_gegen | 100 | 1.86 ± 0.12 | 0.76 ± 0.15 | 0.42 ± 0.08 | 1.30 ± 0.08 | 0.43 ± 0.05 | 0.87 ± 0.11 |
| always_lowblock_cp | 100 | 1.67 ± 0.11 | 0.52 ± 0.12 | 0.21 ± 0.05 | 0.77 ± 0.07 | 0.21 ± 0.03 | 0.57 ± 0.08 |
| random_choice | 100 | 1.73 ± 0.13 | 0.53 ± 0.13 | 0.48 ± 0.07 | 1.10 ± 0.07 | 0.52 ± 0.05 | 0.59 ± 0.10 |

### manager − each arm (paired)

| vs arm | n | points (want ↑) | goal_diff (want ↑) | goals_against (want ↓) | xg_for (want ↑) | xg_against (want ↓) | net_xg (want ↑) |
|---|---|---|---|---|---|---|---|
| always_default | 100 | +0.41 ± 0.15 🟢 | +0.70 ± 0.17 🟢 | -0.36 ± 0.11 🟢 | +0.41 ± 0.09 🟢 | -0.35 ± 0.06 🟢 | +0.76 ± 0.11 🟢 |
| always_gegen | 100 | +0.00 ± 0.00  | +0.00 ± 0.00  | +0.00 ± 0.00  | +0.00 ± 0.00  | +0.00 ± 0.00  | +0.00 ± 0.00  |
| always_lowblock_cp | 100 | +0.19 ± 0.14 ↗🟢? | +0.24 ± 0.15 ↗🟢? | +0.21 ± 0.08 🔴 | +0.53 ± 0.09 🟢 | +0.22 ± 0.06 🔴 | +0.30 ± 0.10 🟢 |
| random_choice | 100 | +0.13 ± 0.14 ↗🟢? | +0.23 ± 0.17 ↗🟢? | -0.06 ± 0.10 ↗🟢? | +0.20 ± 0.09 🟢 | -0.08 ± 0.06 ↗🟢? | +0.28 ± 0.10 🟢 |

Check, manager − always_gegen points with SE over seeds (mean of each seed's matches): +0.000 ± 0.000 (n=100 seeds, 100 matches).

Check, manager − random_choice points with SE over seeds (mean of each seed's matches): +0.130 ± 0.141 (n=100 seeds, 100 matches).

### manager − always_gegen, points, by gap and by habit (paired)

| group | n | points diff (want ↑) |
|---|---|---|
| weaker | 35 | +0.00 ± 0.00  |
| equal | 35 | +0.00 ± 0.00  |
| stronger | 30 | +0.00 ± 0.00  |
| short_passer | 20 | +0.00 ± 0.00  |
| long_baller | 20 | +0.00 ± 0.00  |
| dribbler | 20 | +0.00 ± 0.00  |
| quick_counter | 20 | +0.00 ± 0.00  |
| through_ball | 20 | +0.00 ± 0.00  |

Checkpoint 100 (`runs/manager_v1/eval_v1b_0100/summary.md`, same seeds, n = 100): greedy = gegen at
all 1881 decisions; every row identical to the table above, manager − always_gegen +0.00 ± 0.00 on
every measure.

## 6. When it switches

It does not: greedy = gegen at every decision. Mean probability per style over the 1881 decisions
the manager met in the checkpoint-50 evaluation (`python -m manager.v1.probe`; means over decisions,
a description of the policy, not a test):

| situation | ckpt 50: default / gegen / lowblock_cp | ckpt 100: default / gegen / lowblock_cp |
|---|---|---|
| ahead, 60-90 min (253 decisions) | 0.22 / 0.53 / 0.25 | 0.04 / 0.86 / 0.11 |
| level, 60-90 min (221) | 0.22 / 0.54 / 0.24 | 0.04 / 0.87 / 0.10 |
| behind, 60-90 min (95) | 0.23 / 0.54 / 0.23 | 0.04 / 0.88 / 0.09 |
| weaker (663) | 0.23 / 0.52 / 0.24 | 0.05 / 0.84 / 0.11 |
| stronger (547) | 0.22 / 0.52 / 0.26 | 0.05 / 0.83 / 0.12 |
| against long_baller (366) | 0.23 / 0.52 / 0.25 | 0.05 / 0.84 / 0.11 |
| against quick_counter (359) | 0.23 / 0.52 / 0.25 | 0.05 / 0.83 / 0.12 |

Every other row of the probe is within 0.02 of these. Low block is not more likely when ahead late
or when weaker, where the screens say it should be.

## 7. What broke and why

- **Where it breaks:** the link from "the situation" to "the style choice". The policy has the score,
  time and opponent signals in its observation and does not use them; training moved one fixed
  preference (gegen 0.52 → 0.84, default 0.23 → 0.05), the best average style.
- **Hypothesis (not tested):** the only reward is full-time points (SD ≈ 1.6 per match). One decision
  changes the expected points by a few hundredths; the situational gains in the screens (≈ 0.1-0.4
  points in some habit × gap cells) are spread over ~18 decisions per match. With 3000 matches the
  per-decision signal is buried in match noise, so PPO finds only the average ranking. The style
  shares during training (§4) fit this: they drift as a whole, not by situation.
- Not the cause: leftover settings (P0 PASS), difficulty (order PASS), triggers (all 9 fire),
  leakage (none: the policy uses no situation at all).

## 7b. Screen: does any switching beat always gegen? (2026-12-09, `runs/manager_v1/screen_rules/summary.md`)

Two hand rules, score and time only: gegen, and low block + counter-press when ahead after 60 min
(`rule_ahead60`) or whenever ahead (`rule_ahead`). Screen seeds 15800-15899 (one habit × gap per seed),
paired with always_gegen replayed in the same run. Primary measure named before the run: points.

| rule − always_gegen (n = 100 matches) | points (want ↑) | goals against (want ↓) | net xG (want ↑) |
|---|---|---|---|
| rule_ahead60 | +0.04 ± 0.03 ↗🟢? | +0.00 ± 0.02 ⚪ | −0.07 ± 0.04 ↘🔴? |
| rule_ahead | +0.04 ± 0.05 ↗🟢? | −0.02 ± 0.06 ⚪ | −0.19 ± 0.06 🔴 |

By gap (points, secondary; 6 groups): weaker +0.11 ± 0.08 (rule_ahead60) and +0.17 ± 0.12
(rule_ahead), n = 35 each; equal +0.00 both; stronger +0.00 and −0.07 ± 0.07.

**Where it breaks:** the rules switch to low block in 52-54 of 100 matches, but the result changes in
only 2 (rule_ahead60) or 5 (rule_ahead) of them: gegen already holds almost every lead. Low block when
ahead does not concede less (goals against ±0.02) and scores less (net xG down). So the most a
score-state switch is worth here is about +0.04 points per match, mostly when weaker. That is about a
third of the oracle estimate (+0.13) and far below what 3000 training matches can detect from
full-time points (§7), which fits the collapse to gegen.
Hypothesis: the habit-based gains in the screens (low block vs long balls / short passing) need the
manager to read the opponent; the score-state gains, the easiest to read, are close to zero.

## 8. What is next (proposals, Tejas's call)

1. Done (§7b): score-state switching is worth about +0.04 points per match at most; a retrain can
   only gain from reading the opponent's habit (oracle ≈ +0.13 at equal strength).
2. **Denser reward:** per-window xG for − against + goals (as `manager/ai_env.py`), points kept as the
   test measure; retrain (~2 h for 3000 matches).
3. Longer training alone: unlikely to help if the hypothesis in §7 holds.
