# Moment policies: report (branch `moment-policies`)

Brief: `docs/handoff/moment-policies/brief.md`. Plan: `docs/handoff/moment-policies/plan.md`.
Contract: `docs/policies/CONTRACT.md`.

## Verdict per piece

| Piece | Owner | Status |
|---|---|---|
| A: mid-match handover | Rolando | not started |
| B: counter-press hunters | Rolando | not started |
| C: `Aggressive_MF` as low block's counter carrier | Rolando | not started |
| D: set pieces, one fixed taker | Rodrigo | not started |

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

## Seeds (proposal, brief §2.1)

Rolando 14001–14999, Rodrigo 13001–13999. Never reuse a seed between a screen, training and a counted
run. Each use is written here before it is run.

| Use | Owner | Seeds | Machine |
|---|---|---|---|
| | | | |

## Tables

(want ↑/↓, mean ± SE over matches, n)

## What broke and why

## What is next
