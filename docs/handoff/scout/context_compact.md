# Scout — compact context (paste this as the first message of a fresh chat)

Repo: the team repo (your existing clone), branch **`scout`** (worktree `~/projects/rl_scout`).
Project: Google Research Football, patched; a manager switches our team style; demo opponent = a human.
We model humans as 6 on-ball "habits" and need to know where each habit loses the ball.

Why: Tejas's first look (576 saved matches, `runs/habit_weakness/summary.md`): vs our gegen2 the dribbler
loses 31.1 ± 1.0 balls per match and 4.85 ± 0.44 become our shots; the long ball only 24.5 ± 0.8 and
2.12 ± 0.39. The scout does this at scale (7200 matches) with more context per loss.

The job: run already-written, tested code. **Write no code.** `manager/scout.py` plays seeds 20001-20200 (36
matches each: our gegen2 / lowblock_cp × 6 habits × weaker / equal / stronger), logging every ball lost to
`runs/scout/{matches,losses}.jsonl`; `manager/scout_report.py` writes `runs/scout/report.md` (7 sections);
`manager/scout_check.py` checks everything (exit 1 on FAIL); `ops/scout_loop.sh` runs blocks of 10 seeds.

Rules: follow `docs/handoff/scout/plan.md` step by step; on ANY difference from "what you should see": STOP,
write `docs/scout/STOP.md` (step, command, last 40 lines, expected), push, tell Tejas. Never change code,
never edit DECISIONS.md, never touch `~/projects/rl_ppo` or other branches, `nice -n 19`, ≤ 6 processes,
commits without Co-Authored-By / Generated-with lines, every number from a script output with its path.

Pass marks (proposals, Tejas's call): P0 pinned engine paths + golden ALL PASS; P1 ≥ 100 full seeds, checks pass;
P2 top weak spot same in odd/even seeds in ≥ 9 of 12 rows; control: real spread > 2 × shuffled.

Quiet failures: 1 stale engine (pin + path check + golden); 2 wrong folder for `python -m`; 3 difficulty not
applied (assert = STOP); 4 machine differences (golden FAIL = STOP); 5 SE over losses instead of matches
(report does matches); 6 crashed match counted twice (check catches); 7 disk (don't commit losses.jsonl); 8 a column silently all zero = STOP; 9 ball up to 5 m outside the pitch is real.
Units: s = seconds of play (10 steps = 1 s, match = 300 s); minute = match clock (90).

Full detail: `docs/handoff/scout/brief.md`; steps: `docs/handoff/scout/plan.md`.
