# Manager v1 (style switcher): report

*In progress. Branch `manager-v1` from `origin/attack-run` 614a181 (contains f48acf4).*

## 1. Assumptions

- Engine pin: `ops/local/engine_mv1` (symlinks + copied `libgame.dylib`), inside this clone
  (`~/projects/rl_mv1`, a git worktree of `~/projects/rl_project`), as `plan.md` step 4 says.
  HANDOVER §0 rule 6 names `~/projects/rl_marking/ops/local/`, which does not exist on this Mac; the
  plan's path was used. Flagged as a conflict for Tejas (rule 3).
- P0 run with the plan's fallback (SWITCH + CONTROL): the KICK-OFF part needs
  `runs/style_habit_screen/npz/` traces, which are not in git (`FileNotFoundError`).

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

**P0: PASS** (12 of 12 switches identical to a fresh environment; control differs). KICK-OFF not run
(traces not on this machine).

## 3. Engine pin, machine, speed

- Engine: `ops/local/engine_mv1` (built from `attack-run` 614a181 with `./build.sh`, 2026-12-08).
- Machine: Aniketh's MacBook (Apple M1, macOS, arm64).
- Measured (`manager/v1/check.py gap`, 18 matches on 6 processes, nice 19): **13 s of one process per
  match; 2.1 s per match wall-clock on 6 processes** (Tejas's estimate was ~56 s per match). 1000
  matches ≈ 35 min.
- Difficulty sanity (screen, seeds 15801-15806, habit dribbler, always_gegen; goal difference mean ±
  SE, n = 6 matches each): weaker −0.17 ± 0.17, equal +0.17 ± 0.48, stronger +2.50 ± 0.34.
  **Order stronger > equal > weaker: PASS** (`runs/manager_v1/checks/gap_matches.jsonl`).
- Smoke: a match ends at engine step 3001, not 3000; the last decision plays on to the final whistle,
  so every match is exactly 30 decisions.
