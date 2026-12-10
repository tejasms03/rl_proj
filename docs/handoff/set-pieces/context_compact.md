# Set pieces — compact context (paste as the first message to your Claude)

Repo: the team repo, branch **`set-pieces`** (worktree `~/projects/rl_setp`). Read
`docs/handoff/set-pieces/brief.md` (rules, specs, traps) and follow `docs/handoff/set-pieces/plan.md`
step by step. **Rules: run only the plan's commands; after each step compare with "see:"; on any
difference STOP and write `docs/set_pieces/STOP_<date>_<name>.md`; never guess, never "improve"; only the
files in brief §2.3; no `docs/DECISIONS.md` edits; commits without "Co-Authored-By"/"Generated with"
lines; every number from a file, with its path; if documents disagree, STOP and ask Tejas.**

Project: Touchline, patched Google Research Football 11 v 11, our team = left. 10 steps = 1 s,
3000 steps a match. V2 (`gegen2`) is the style the team plays.

Why: Tejas wants a **free-kick kicker policy** (kick type, direction, where) and then a **team policy**
for the players around him, trained on **net xG** (xG for − xG against + goals, the manager's reward)
over the 15 s after the whistle. V2 gets 3.25 ± 0.14 free kicks per match in its own half and 0.50 ±
0.05 in theirs; the 10 s after the own-half ones are worth 0.117 ± 0.015 xG per match (n 200,
`attack-run` `runs/vs_plain_ai_test/npz`).

The job (two people; divide phases 2-5 between you, write the split in the report):
1. Setup on each machine: build the engine, pin it under `runs/local/engine_sp`, import checks.
2. **Blocker:** the engine takes our free kick itself when our kicker is policy-controlled
   (`ops/diag/set_piece_control_check.py 16219 626`: all six lines `restart at step 5, ball 8 steps later
   at [  8.8 -13.5]`). Fix it in `humancontroller.cpp` / `playercontroller.cpp` / `referee.cpp` only; must
   stay inert for AI-only play (`manager.marking_check --inert-trace` / `--compare` → `INERT: identical`).
3. Pools with `manager.moment_pool set_piece --ours gegen2`: train 14800-14899, eval 14900-14919, test
   14920-14989; write `manager/set_piece_eval.py` (spec in brief §2.2: policy greedy vs always-defer on
   every moment, SE over match seeds; `--defer-twice` control).
4. Train `mappo.run --preset SP_kicker --seed 1` (1000 updates), freeze PM1, test on the test pool.
5. Only if PM1 passes: `--preset SP_team --seed 2` from the kicker checkpoint, same test.

Pass marks (proposals, Tejas confirms; frozen with sha256 before a counted run):
- PM0: AI line unchanged; ≥ 4 of 5 policy lines > 1 m from it, ≥ 2 differing > 1 m from each other;
  `INERT: identical`.
- Pools: train ≥ 150 moments, test ≥ 60, else STOP.
- Control: `--defer-twice` on the eval pool → B − A = 0.000 everywhere.
- PM1: kicker `net` B − A > 0 by > 2 SE (over seeds); `xg_against` not worse by > 2 SE.
- PM2: team `net` B − A > 0 by > 2 SE.
A "no better than the AI" result is valid.

Quiet failures (brief §3):
1. The policy's kick silently replaced by the AI's (happened 2026-12-09).
2. Engine fix changes AI-only play: inert check.
3. Stale/installed engine imported: check both import paths.
4. `ops/local/` is not git-ignored here: pins go in `runs/local/`.
5. Levers dropped after `set_state`: the defer-twice control must be exactly 0.
6. Pools are engine states: valid after the fix only if the fix is inert.
7. Test pool never touched before the counted run; SE over seeds, not moments.
8. Taker rule (nearest player at the whistle) unchanged.
9. Difficulty 0.95 both sides from the pool config (the preset's 0.05 is for drills only).
10. No injury time in pools.
11. Few moments: report n moments and n seeds everywhere.
12. Commit only your phase's files; no `runs/`, no `.pt`.
