# Moment policies: report (branch `moment-policies`)

Brief: `docs/handoff/moment-policies/brief.md`. Plan: `docs/handoff/moment-policies/plan.md`.
Contract: `docs/policies/CONTRACT.md`.

## Verdict per piece

| Piece | Owner | Status |
|---|---|---|
| A: mid-match handover | Rolando | **PASS** (2026-12-08): inert, clean handback, control fails as it should; contract 4/4 |
| B: counter-press hunters | Rodrigo | in progress (2026-12-08): engine baseline 0.79 won back in 10 s (40 matches, Linux); hunter task, reward audit and preset `B_hunters` built; not trained yet |
| C: `Aggressive_MF` as low block's counter carrier | Rolando | **FAIL** (2026-12-08, frozen, 40 matches): fewer final-third reaches (−0.083 ± 0.023), more balls lost (+0.139 ± 0.020). Low block keeps the AI carrier |
| D: set pieces, one fixed taker | Rolando | **STOP at D1** (2026-12-08): our free kicks in their half are rare (0.19 per match, 2 within 30 m in 120 matches); a shot from each spot would be worth 0.020 xG per match. D2-D5 not started |

Split (2026-12-08, Rolando's call; differs from the brief's suggestion in §2.0): Rodrigo takes B, the
defending piece, in place of whole-player defender drills (D_box, D3a/D3b), which are paused. Until A
exists he works on what doesn't need it: harvesting "just lost it" snapshots, the engine baseline and
how its tackles fail, the hunter reward and its audit, and the residual "overrule" head in `mappo/`.
Rolando does A first (B needs it), then C, then D; Rodrigo's `assist` stays the warm start for D3.

## Setup (phase 0, 2026-12-08)

- `moment-policies` = `attack-run` (cd03379) + merge of `mappo-of` (63fdb93).
- Conflicts in `outfield/env/env.py` and `outfield/env/actions.py`, both sides kept: `ai_slots` and
  `attack-run`'s per-game reseed (with `reverse_team_processing`); `mappo-of`'s `fetch_first_touch`,
  `no_dribble` and drill rewards. `mappo-of`'s own reseed (`ENGINE_SEED_STEP`) is dropped so the
  manager's frozen tests keep their seed sequence. Drill runs on this branch therefore draw different
  engine seeds per game than on `mappo-of`; numbers from before the merge are not directly comparable.
- Checks on macOS (Rolando's machine), engine rebuilt: `tests/test_policy_contract.py` 3 passed,
  1 xfailed; `tests/test_env_ai_slots.py` pass; `test_mappo_core`, `test_smallsided`,
  `test_env_rewards`, `test_env_actions`, `test_env_wrapper`, `test_finishing`,
  `test_env_reset_variety`, `test_determinism`: 188 passed.

## Piece A: handover (2026-12-08, macOS, Rolando's machine)

Built: `OutfieldEnv.set_policy_slots`, `get_state` / `set_state`, `actions["defer"]`,
`manager/policy_runner.py` (`run_match`, triggers `CounterPress`, `Periodic`, `Never`). Two
decisions (Rolando, 2026-12-08), both in `docs/policies/CONTRACT.md`: the residual default is a
per-step `defer` flag (the AI's real action), not the shadow command mapped onto our heads; a
player handed back mid-kick finishes the kick first (≤ 1 s).

| Check (brief §4 A) | Result |
|---|---|
| Inert, env: `set_policy_slots(())` every step vs none, 400 steps | identical 🟢 |
| Defer every step vs AI slots, 400 steps | identical 🟢 |
| Inert, match: runner vs `engine_styles.play`, seed 14010, gegen v dribbler; `Never`, and `DeferAI` hunters in 33 counter-press windows (774 steps) | identical on every key 🟢 |
| Snapshot replay (plan step 12): same env, fresh env, another process; AI and random-policy control, 100-200 steps | identical 🟢 (levers re-applied after `set_state`; without that it diverges at step 3) |
| Handback mid-run: the AI chooses for him within 1 s, held buttons released, he moves | 🟢 |
| Handback mid-kick: the kick ends (struck / missed / expired) within the 1 s wind-up, then the AI | 🟢 |
| Whole match switching 3 random slots every 2 s (seed 14020) | finished, 75 windows 🟢 |
| Control: hunters idle (`FollowAI`) vs deferring (`DeferAI`), seeds 14020-14025, gegen v dribbler | hunters' speed in windows (want ↓ when idle) 6.0 → 1.0 m/s, −4.97 ± 0.19 (n 6) 🟢; won back within 10 s 0.80 → 0.63, −0.16 ± 0.06 (n 6) 🟢 |

After merging `attack-run` 3b9669f (through-ball habit v2, crosser v3; engine rebuilt): all suites
pass again and the runner is still inert vs `engine_styles.play` (seed 14010, gegen v through_ball,
25 counter-press windows, identical).

**For B (Tejas's reply, 2026-12-08):**
- Runner windows now record who won it back (`won_by`) and end on a free kick or penalty as
  `foul` (a failed window). `policy_runner.window_measures(d)`: windows, won back, won back by a
  hunter, median time to win it back, foul share (`foul_ours`: they take the kick). On seed 14031,
  gegen v quick counter: AI hunters (`DeferAI`) won back 0.79 (= `press_measures`), by a hunter
  0.63, median 0.9 s, fouls 0.08; idle hunters (`FollowAI`) 0.50, 0.12, 2.2 s, 0.27. All fouls ours.
- **A policy can slide under gegenpress:** `set_press_slide("left", False)` turns off only the
  engine's own slides. Hunters sent `defend = sliding` executed a slide on 1167 hunter-steps with
  it False vs 1276 with it True (seed 14030, gegen v dribbler, 22 / 21 windows).

Note for B: with the AI hunting, gegenpress v dribbler already wins the ball back within 10 s
in 0.80 of the counter-press windows (6 matches, `DeferAI` arm). Headroom is ~0.2.

## Piece C: `Aggressive_MF` as low block's counter carrier (2026-12-08, macOS)

Pass mark frozen before the counted run: `runs/carrier_test/PREREGISTERED.md` (+ `frozen.sha256`,
commit 3843ff3). Harness: `manager/carrier_test.py`. Deep regain = we win the ball in open play in
our half; each regain replayed twice from the same snapshot: `ai` (the AI keeps the carrier) vs `amf`
(Aggressive_MF, greedy, ≤ 5 s, then the AI). Harness check: a `DeferAI` carrier reproduces `ai`
exactly (6/6).

**Counted run, seeds 14200-14239 (40 matches, 436 regains, habits rotated 8 each): FAIL 🔴**

| measure, 10 s after the regain (want) | ai | amf | amf - ai (mean ± SE over matches, n) |
|---|---|---|---|
| final third reached (↑) | 0.186 | 0.106 | −0.083 ± 0.023 (40) 🔴 |
| ball lost (↓) | 0.830 | 0.968 | +0.139 ± 0.020 (40) 🔴 |
| our xG (↑) | 0.006 | 0.002 | −0.004 ± 0.002 (40) 🔴 |
| carrier's spell (info) | 1.66 s | 1.33 s | −0.33 ± 0.06 s (40) |

Worse against every habit (final third −0.01 to −0.13, lost +0.08 to +0.20 per regain). The
screen (14100-14119, 20 matches, `runs/carrier_screen/summary.md`) said the same: −0.107 ± 0.031,
+0.109 ± 0.027.

**Why it breaks (diagnosis, 111 regains, seeds 14100-14109):**
- **The situation isn't its drill.** 85% of deep regains happen with an opponent within 2 m (median
  0.9 m); even the AI loses it within 10 s in 90% of those. `ss_4v4_midfield` starts with the ball
  at its feet and room to run.
- **It doesn't play its drill behaviour in 11 v 11.** It walks on 61% of steps (sprints 18%), and
  39% of its moves point backward; in the drill it sprint-dribbled to the final third in 4.4 s.
- **It can't pass**: its ball head collapsed to "none" in training, so it loses the AI's way out of
  pressure (a team-mate has the ball next: AI 12%, amf 5%) and is tackled instead (lost 62% vs 44%).

**What it means:** low block keeps the AI carrier; per the plan, no training for C. But the AI itself
loses the ball within 10 s after 83% of deep regains and reaches the final third after 19%: the
counter's weak point is the first 1-2 s under pressure, not the run. A residual carrier policy trained
on exactly these moments (snapshots from `carrier_test.harvest`, `defer` by default) has far more
room than the hunters (~0.2); proposal for Tejas, not started.

## Piece D1: our set pieces now (2026-12-08, macOS): STOP

`manager/set_piece_measure.py`, seeds 14300-14339, each with our side default, gegen and lowblock
(120 matches), theirs one habit per seed in rotation; nothing handed over. Full table:
`runs/set_piece_measure/summary.md`.

**Taker rule (corrected the same day).** The first version took "the next team on the ball" as the
taker and reported 1.56 of our free kicks in their half per match with 0.000 xG, and ~0.30 xG per
match from a shot at each spot. Wrong: those were mostly **their** free kicks right after our
possession in their half (2.03 ± 0.14 per match, most likely offsides against us), after which we
often win their clearance first. The engine places the taker ~2.2 m from the ball and walks him in,
so the taker is the player of either team nearest the ball at the whistle (checked: 100% of free
kicks have him 1.5-3 m away, median 2.26 m). Numbers below use that rule.

| ours, per match (all styles, n 120) | count | our xG within 10 s | our shots within 10 s |
|---|---|---|---|
| free kick in their half | 0.19 ± 0.05 | 0.016 ± 0.007 | 0.04 ± 0.02 |
| free kick in our half | 1.67 ± 0.18 | 0.039 ± 0.013 | 0.09 ± 0.03 |
| corner | 0.17 ± 0.04 | 0.023 ± 0.010 | 0.06 ± 0.02 |
| penalty | 0.01 ± 0.01 | 0.002 ± 0.002 | 0.01 ± 0.01 |

- **Stop rule (plan step 20): our xG from free kicks in their half 0.016 ± 0.007 per match < 0.05 → skip D3-D4.**
- **Not much to win either:** 23 of our free kicks in their half in 120 matches, median 54 m from
  goal, 2 within 30 m. A shot from each spot would be worth 0.020 ± 0.005 xG per match by the
  project table. Corners 0.17 and penalties 0.01 per match: too rare for D4 / D5.
- By style, our free kicks in their half: gegen 0.47, default 0.05, lowblock 0.05 per match.
- **Side finding for the manager:** our team concedes ~2 free kicks per match in their half right
  after having the ball there (likely offside). Not checked against an offside flag (the engine
  doesn't report one).

## B: counter-press hunters (2026-12-08, Linux/WSL, Rodrigo's machine)

**Engine baseline** (`manager/hunter_baseline.py`: whole matches, gegenpress, hunters defer every
step; seeds 13201-13240, 10 matches per habit; mean ± SE over matches, n 40; tables in
`runs/hunters/train/summary.md` and `failures.md`). The 8-match screen (13101-13108) gave 0.83 ± 0.02.

| Per window | Engine |
|---|---|
| Windows per match | 30.2 ± 0.9 |
| Won back within 10 s (want ↑) | 0.79 ± 0.01 |
| Won back by a hunter (want ↑) | 0.57 ± 0.01 |
| Median s to win it back (want ↓) | 1.54 ± 0.08 |
| Ended by a foul (want ↓) | 0.09 ± 0.01 |
| Foul of ours, by `window_measures` ("next team on the ball"; over-counts, see below) | 0.05 ± 0.01 |
| Not won in 10 s (want ↓) | 0.08 ± 0.01 |
| Play stopped | 0.04 ± 0.01 |

By habit, won back: short_passer 0.78 ± 0.03, long_baller 0.77 ± 0.03, dribbler 0.80 ± 0.02,
quick_counter 0.79 ± 0.01 (n 10 each).

**How the windows end** (`manager/hunter_failures.py`, the same 40 traces, 1208 windows pooled;
the trace has no tackle actions, so "close" is a hunter within 2 m of the ball): hunter off the
carrier 0.408, hunter on a loose ball or cut pass 0.168, another outfield player 0.205, our keeper
0.011; foul ours 0.017, foul theirs 0.070 (taker = nearest player at the whistle); time-out bypassed (ball behind all 3 hunters) 0.041,
time-out with a hunter close 0.034, time-out with none close 0.002; play stopped, ball ours 0.026,
theirs 0.018. In the 93 windows not won, the closest a hunter got was 0.7 m (median), the ball
gained 36.6 m toward our goal (median) and reached our third in 74% (17% of the windows won back).
Reading: the hunters reach the ball; the room is tackle timing and fouls, about 0.09 of the
windows (our fouls, bypassed, close and not won). The dribbler's failures are mostly
close-not-won (0.058).

**Whose foul** (`manager/hunter_foul_check.py`, the 105 windows ended by a foul): the taker (the
player nearest the ball on the set piece's last step, 1.0 m median) is the team of the player
nearest the ball at the whistle in 105 of 105, and "the next team on the ball" in 0.33. Ours is
the foul in 0.19 of them (20 windows, 0.017 of all windows); in 85 they foul our presser and we
get the kick, which the pass mark still counts as a window not won. `window_measures`' `foul_ours`
uses the next-team rule and reads 0.05; the hunter task uses the nearest-at-the-whistle rule
(engine on the evaluation pool: foul_ours 0.012 ± 0.005, foul_theirs 0.072 ± 0.013, won back
0.804 ± 0.019, n 419; defer vs the AI alone identical on 20 of 20 moments).

**Hunter task** (`outfield/env/moment.py` `HunterTask`, pool trigger `lost_ball`): ends as
`CounterPress.end`, except that our keeper on the ball ends the window as "keeper" (no regain
paid; 1% of windows) and a foul is split by the taker (nearest player at the whistle, as D1).
Nothing is played on after the window. `manager/hunter_pool_check.py` gives the engine's numbers on
a pool as the task counts them; the gate is read against that.

**Reward audit (docs/reward_audit.md), preset `B_hunters`:** won_back +1, foul_ours −1,
our_third −0.5 (theirs on the ball at x < −1/3 in the window, only when the moment started outside
it), overrule −0.003 per step a hunter doesn't defer (≤ −0.3 a window). The "goal" is a regain.

| Check | Numbers | Result |
|---|---|---|
| 1. Endings | won back +1; won back after they reached our third +0.5; time-out, play stopped, their foul, keeper 0 (−0.5 if they reached our third); our foul −1 (−1.5); overrule 0 to −0.3 on top | |
| 2. Goal dominance | best without a regain 0 vs worst regain 0.5 − 0.3 = 0.2 | PASS, margin 0.2 |
| 3. No free exit | failed attempt = time-out, 0 or −0.5. Knocking the ball out of play pays the same 0 (the pass mark counts it as not won); their foul 0 and the hunters can't cause it; our foul −1, below. No ending is cheaper than a failed attempt | PASS |
| 4. Safe vs try | safe = never challenge: no foul, no regain by a hunter, 0 at best (idle hunters lose 0.16 of the regains, Piece A). Trying pays p_win − p_foul; the engine's hunters: 0.57 vs 0.02 | PASS |
| 5. Risky actions | a challenge that wins +1 or fouls −1: c* = 1 / 2 = 0.5 of challenges that end one way or the other must win; the engine's ratio is 0.57 / 0.59 = 0.97. Watch the time-out share: a foul at −1 could make the policy stand off | PASS, one thing to watch |
| 6. Caps | every outcome term once a moment; overrule ≤ 0.3 per hunter | PASS |
| 7. Potential terms | none | n/a |
| 8. Discount | terminal reward at the window's end, ≤ 100 steps: 0.99^100 = 0.37, median 15 steps 0.86. A fast regain is worth more than a slow one, as wanted | PASS |

**Run 1** (`runs/B_hunters/20261208_230620_s1`, 300 updates, 370 steps/s, reward as audited,
unpaired; evaluation: 200 held-out moments, greedy, every 25 updates): won back 0.76, 0.78, 0.80,
0.73, 0.73, 0.75, 0.71, 0.71, 0.67, 0.74, 0.75, 0.75 (mean 0.74) against the engine's 0.804 ± 0.019
on the same pool. Not won in 10 s 0.12 (engine 0.08); our fouls 0.01-0.02 (as the engine). Flat
from update 25, and the overruled steps grew through the run: overruling with Midfielder_Policy's
habits costs regains, and the trainer never saw it (terminal reward, most of its variance is the
moment, ~80 moments an update, and the entropy bonus pushes a 2-way head at 0.95 toward 0.5).
**Negative result for the unpaired set-up.**

**Change for run 2: paired reward.** Each outcome term is paid minus the engine's on the same
moment (`hunter_pool_check --write` stores it in the pool; deferring reproduces the engine exactly,
20 of 20). Deferring pays exactly 0; only the moments the policy turns carry reward. The audit's
endings shift by a constant per moment, so its checks hold; the evaluation's `returns.won_back` is
now policy minus engine on the same moments. Also entropy 0.001 and 16 games.

## C2: residual carrier after deep regains (2026-12-08; built, not trained yet)

Proposed to Tejas after C: the AI carrier loses the ball within 10 s after 83% of our deep regains.
Shared machinery (B uses it too):
- **Defer head** (`model.defer_head`, opt-in; ordinary presets and checkpoints are unchanged): a
  2-way head per player, 1 = the AI's own action this step. On a deferred step only the defer head
  is trained (the other heads are not executed); a deferral the policy chose is not "overridden".
  Starts at P(defer) = `model.defer_init`. Old checkpoints load into it (fresh defer head).
- **`MomentEnv`** (`outfield/env/moment.py`, `env.moment`): every episode is one moment from a
  snapshot pool; levers re-applied; the moment's slots handed to the policy and the only ones that
  may defer (`obs["masks"]["defer"]`; the trainer trains exactly those rows). At the window's end
  the env hands back, plays the AI on to the horizon inside that step and pays the outcome there.
  Tasks: `carrier` (B: add a hunter task with the same interface).
- **Pools** (`manager/moment_pool.py`): triggers `deep_regain` (C2) and `lost_ball` (B).
  Built: `runs/pools/deep_regain_lowblock_train.pkl` (seeds 14500-14599, 1177 moments, 79 MB) and
  `..._eval.pkl` (14600-14619, 251 moments). Not in git (size): rebuild with the command in the file.
- Checks (`tests/test_moment_env.py`): a policy that always defers reproduces the `ai` arm of
  `carrier_test.replay` exactly on the same moments; overrule is paid on the policy's row only;
  the defer head is opt-in and old checkpoints load. All suites pass (211).
- Smoke (`--preset C2_carrier`, 2 updates): one trained row per step (critic rows 1600 / 1600
  steps), overrule on ~5% of steps, first PPO ratio exactly 1, evaluation on the held-out pool;
  59 steps/s (each moment's last step plays the AI on to 10 s).

**Reward audit (docs/reward_audit.md), preset `C2_carrier`:** final_third +1, lost −0.3, xg +1 × xG,
overrule −0.005 per step (≤ −0.25 a window). Outcome over 10 s from the regain; the "goal" is
reaching the final third.

| Check | Numbers | Result |
|---|---|---|
| 1. Endings | reach, not lost +1 (+xG); reach then lost +0.7; kept (neither) 0; lost −0.3; play stopped: what follows (their throw-in → lost −0.3); overrule 0 to −0.25 on top | |
| 2. Goal dominance | best without a reach: kept 0 (+ rare xG from outside the final third, ~0.02) vs worst reach 0.7 − 0.25 = 0.45 | PASS, margin 0.45 |
| 3. No free exit | kick it out → usually their throw-in → lost −0.3 (= a failed attempt); ending the window early ends nothing (the AI plays on to 10 s). "Kept" (0) is above a failed attempt on purpose: keeping the ball after a regain is the second thing we want (pass mark: lost not higher) | PASS with a caveat |
| 4. Safe vs try | p* = (0 + 0.3) / (1 + 0.3) = 0.23 vs the AI's reach 0.19: a perfectly safe keep would beat trying below 23% reach. No safe keep exists (the AI loses 83%), and both ways out (lose less, reach more) are what the pass mark asks | PASS with a caveat |
| 5. Risky actions | c* = 0.3 / 1.3 = 0.23 for a forward dribble or pass vs ~0.19 success now; the loss is mostly paid anyway (83% baseline), so the marginal cost of trying is smaller than c* says | caveat: watch overrule and reach early |
| 6. Caps | final_third and lost once a moment; xG bounded by shots in 10 s; overrule ≤ 0.25 | PASS |
| 7. Potential terms | none | n/a |
| 8. Discount | terminal reward at the window's end, ≤ 50 steps: 0.99^50 = 0.61, typical 15 steps 0.86 | PASS |
| 9. Signal share | after the run | — |

## Seeds (proposal, brief §2.1)

Rolando 14001–14999, Rodrigo 13001–13999. Never reuse a seed between a screen, training and a counted
run. Each use is written here before it is run.

| Use | Owner | Seeds | Machine |
|---|---|---|---|
| A: tests (`test_moment_handover.py`) | Rolando | 14001, 14003-14006, 14999 | macOS |
| A: probes (snapshot replay) | Rolando | 14001-14002 | macOS |
| A: runner inert check | Rolando | 14010 | macOS |
| A: control check + periodic switching | Rolando | 14020-14025 | macOS |
| A: slide check; window measures | Rolando | 14030; 14031 | macOS |
| C: screen (used 14100-14119; diagnosis 14100-14109) | Rolando | 14100-14149 | macOS |
| C: counted run (used 14200-14239) | Rolando | 14200-14299 | macOS |
| D1: measurement | Rolando | 14300-14339 | macOS |
| C2: training pool | Rolando | 14500-14599 | macOS |
| C2: evaluation pool (during training) | Rolando | 14600-14619 | macOS |
| C2: counted test (reserved) | Rolando | 14700-14799 | macOS |
| B: engine baseline screen (`manager/hunter_baseline.py`) | Rodrigo | 13101-13108 | Linux (WSL) |
| B: training snapshots + engine baseline on them | Rodrigo | 13201-13240 | Linux (WSL) |
| B: tests (`test_moment_env.py`, hunter) | Rodrigo | 13001 | Linux (WSL) |
| B: training pool (`lost_ball`, gegen) | Rodrigo | 13500-13599 | Linux (WSL) |
| B: evaluation pool (during training) | Rodrigo | 13600-13619 | Linux (WSL) |

## Tables

(want ↑/↓, mean ± SE over matches, n)

## What broke and why

## What is next
