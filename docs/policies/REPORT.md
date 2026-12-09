# Moment policies: report (branch `moment-policies`)

Brief: `docs/handoff/moment-policies/brief.md`. Plan: `docs/handoff/moment-policies/plan.md`.
Contract: `docs/policies/CONTRACT.md`.

## Verdict per piece

| Piece | Owner | Status |
|---|---|---|
| A: mid-match handover | Rolando | **PASS** (2026-12-08): inert, clean handback, control fails as it should; contract 4/4 |
| B: counter-press hunters | Rodrigo | not started |
| C: `Aggressive_MF` as low block's counter carrier | Rolando | not started |
| D: set pieces, one fixed taker | Rolando, after A and C | not started |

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
| C: screen | Rolando | 14100-14149 | macOS |
| C: counted run | Rolando | 14200-14299 | macOS |

## Tables

(want ↑/↓, mean ± SE over matches, n)

## What broke and why

## What is next
