# Moment policies: where things stand (Rolando → Tejas, 2026-12-08, evening)

Branch `moment-policies` (pushed). Full tables, audits and seeds: `docs/policies/REPORT.md`.
Everything here ran on macOS (Rolando's machine); compare arms only on one machine.

## In one look

| Piece | Owner | State |
|---|---|---|
| A: mid-match handover | Rolando | **PASS**: done, inert, contract test 4/4 |
| B: counter-press hunters | Rodrigo | in progress; everything he needs from A is on the branch |
| C: `Aggressive_MF` as low block's carrier | Rolando | **FAIL** on the frozen test; low block keeps the AI carrier |
| D: set pieces | Rolando | **STOP at D1**: almost nothing to win |
| C2: residual carrier after deep regains (new) | Rolando | built and tested; first training run under way |

## Decisions I need from you

1. **Contract change (A):** policies may return an optional `defer: bool[len(slots)]`; True = the AI
   plays that player that step. It is the residual default, in place of mapping the shadow command
   onto our heads (lossy: 16 directions × 3 speeds). And a player handed back mid-kick finishes the
   kick first (≤ 1 s). Both in `docs/policies/CONTRACT.md` §2 and §4. OK?
2. **Habit rotation for B and the counted runs:** five working habits × 8 seeds (through-ball v2
   in, crosser out) instead of four × 10. Same 80 matches for two arms.
3. **C2 as a slot after B:** the AI loses the ball within 10 s after 83% of our deep regains. C2
   trains a residual carrier on those moments. Go on after the first run, or park it?

## A: handover (done)

- `OutfieldEnv.set_policy_slots(slots)`: slots move AI ↔ policy at any step; `()` hands all back.
- `OutfieldEnv.get_state()` / `set_state()`: engine snapshot + the wrapper's own state; replays
  exactly in the same env, a fresh env, or another process. **Levers are not in the engine
  snapshot: re-apply the setup after `set_state`** (without it the replay diverges at step 3).
- `manager/policy_runner.py`: `run_match(policy, trigger, seed, ours, theirs, out)` with triggers
  `CounterPress`, `Periodic`, `Never`. Trace = `engine_styles.play`'s keys + `policy_slots` +
  `windows`; `window_measures(d)` gives your B measures (won back, won by a hunter, median time to
  win it back, fouls).
- Checks: a whole match with deferring hunters in 25-33 counter-press windows is **identical** to
  `engine_styles.play` (also after merging attack-run 3b9669f); the AI picks a handed-back player
  up within 1 s; idle hunters (control) run 6.0 → 1.0 m/s and win back −0.16 ± 0.06 (n 6).
- **A policy can slide under your gegen setup:** `set_press_slide("left", False)` only switches
  off the engine's own slides (policy slides executed 1167 vs 1276 hunter-steps with it on).
- Note for B: with the AI hunting, gegenpress v dribbler already wins it back within 10 s in
  ~0.80 of the windows (6 matches): ~0.2 of room, as you said.

## C: `Aggressive_MF` as low block's counter carrier (FAIL)

Frozen pass mark (`runs/carrier_test/PREREGISTERED.md`, sha256 committed before the run), seeds
14200-14239, 40 matches, 436 deep regains, habits rotated, paired per regain (AI carrier vs
Aggressive_MF ≤ 5 s, then the AI):

| 10 s after the regain (want) | AI | Aggressive_MF | difference (n 40) |
|---|---|---|---|
| final third reached (↑) | 0.186 | 0.106 | −0.083 ± 0.023 🔴 |
| ball lost (↓) | 0.830 | 0.968 | +0.139 ± 0.020 🔴 |

Why: 85% of deep regains have an opponent within 2 m (median 0.9 m), not its drill's open
start; in 11 v 11 it walks (61% of steps) and often moves backward; it can't pass (its ball head
collapsed in training), so it loses the AI's pass out of pressure. Low block keeps the AI carrier.

## D1: our set pieces (STOP)

120 matches (seeds 14300-14339 × default / gegen / lowblock, habits rotated). Ours, per match:
free kicks in their half 0.19 ± 0.05 (median 54 m from goal; 2 within 30 m in 120 matches),
corners 0.17 ± 0.04, penalties 0.01 ± 0.01. A shot from every free-kick spot would be worth
0.020 ± 0.005 xG per match by the project table. Below the stop rule; D2-D5 not started.

- **Watch the taker rule if you count set pieces:** "the next team on the ball" misreads them.
  The engine places the taker ~2.2 m from the ball and walks him in, so the taker is the player
  nearest the ball at the whistle (100% of free kicks: 1.5-3 m). My first D1 used the wrong rule
  and over-counted our free kicks 8×; corrected the same evening.
- **Side finding:** we concede 2.03 ± 0.14 free kicks per match in their half right after having
  the ball there, most likely offsides (the engine has no offside flag, so inferred).

## C2: residual carrier after deep regains (training now)

Shared machinery (B can use all of it):
- **Defer head** (`model.defer_head`, opt-in; ordinary presets and checkpoints unchanged).
- **`MomentEnv`** (`outfield/env/moment.py`): every episode is one real moment from a snapshot
  pool; the moment's slots go to the policy; when its window ends, the env plays the AI on to the
  horizon inside that step and pays the outcome there. Only the policy's rows are trained.
- **Pools** (`manager/moment_pool.py`, triggers `deep_regain` and `lost_ball`). Not in git (size).
- Check: a policy that always defers reproduces the AI carrier exactly on the same moments.

Run `runs/C2_carrier/c2_first_s1` (300 updates, ~3 h; started 2026-12-08 evening): low block,
1177 training moments (seeds 14500-14599), held-out evaluation on 251 moments (14600-14619),
warm start Midfielder_Policy, P(defer) starts at 0.95. Reward (audited, REPORT.md): final third
+1, lost −0.3, xG +1, −0.005 per overruled step. Gate: final third ≥ 25% (AI 19%). Counted test
reserved on seeds 14700-14799, same paired design as C, pass mark frozen before it.

## Rodrigo (B)

He has B (hunters) instead of whole-player defenders. Ready for him: `CounterPress` trigger,
`run_match`, `window_measures`, `get_state` / `set_state`, the `lost_ball` pool trigger, the defer
head and `MomentEnv` (he adds a hunter task next to `CarrierTask`, same interface: `keys`,
`reset`, `observe`, `window_end`, `outcome`). Foul = failed window, `win_ball` once, as you asked.

## How to check it on your machine

    git fetch origin && git checkout moment-policies && ./build.sh
    PYTHONPATH=upstream:. python -m pytest tests/test_policy_contract.py tests/test_moment_handover.py tests/test_moment_env.py -q
    PYTHONPATH=upstream:. python -m manager.policy_runner --check      # INERT: identical

Not touched: `manager/gegenpress_test.py`, `manager/low_block_test.py`, their pre-registrations,
`docs/DECISIONS.md`, engine habit code.
