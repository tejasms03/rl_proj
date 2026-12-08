# Hand-over: manager on the game-AI team (branch `ppo`, checkout `~/projects/rl_ppo`)

Written 2026-12-08 ~02:00 for an agent taking over (Codex or another Claude). Read `AGENTS.md` and
`CLAUDE.md` first.

## Rules from Tejas (the project owner)

- Replies: verdict first ("Good idea" / "Bad idea" / "Right" / "Wrong" / "Half right"), then a few
  short one-line bullets. No paragraphs, no walls of text. Results first. Plain words.
- Keep checks to the minimum; don't loop through checks. Decide and act.
- Never stop, kill or restart a running job unless he explicitly says so.
- Before launching anything heavy: say cores, time (labelled an estimate), output — then wait for go.
- Tag ideas ON PATH (the manager) or TANGENT.
- No attribution lines in commits (no "Co-Authored-By", no "Generated with").
- Development only: don't suggest meetings or messages to people unless asked. Messages he asks for
  (WhatsApp) are in his voice, no code, framed as suggestions.
- Don't raise deadlines or time pressure.
- Keeper: Bernard's keeper v3 (`models/keeper_v3.pt`) is the keeper of record. Don't replace it.
- `rl/` is reserved for Tejas. Don't touch other people's folders (`docs/roles/*.md`).
- Python: `~/miniconda3/envs/grf/bin/python` with `PYTHONPATH=upstream:.`. pypdf, reportlab and
  scikit-learn are only in `~/miniconda3/bin/python`. `python` is aliased to `sudo python`: use full
  paths. zsh doesn't split command variables: put multi-arg commands in bash scripts.
- Pre-register pass marks (with the date) before a run; paired seeds; mean ± SE over matches.
- Team log (`~/miniconda3/bin/python ~/teamlog.py`): ask Tejas before writing `now`/`tried` entries.

## What's running

| job | command | log / output | ETA | resume after reboot |
|---|---|---|---|---|
| Sweeping test (4 jobs) | `PYTHONPATH=upstream:. python -m manager.sweep test --jobs 4` | `runs/sweep/run.log`, `runs/sweep/matches.jsonl` (448 lines when done) | ~02:30 (an estimate) | rerun the same command; finished matches are skipped |
| Finisher (detached, nohup) | `ops/sweep_finish.sh` | writes `runs/sweep/summary.md`, commits it (no push) | right after the test | rerun `nohup caffeinate -i ops/sweep_finish.sh &` |
| Rush test (paused, waits for free cores) | `ops/rush_resume_when_free.sh` (detached) then `ops/rush_run.sh` | `runs/sweep_rush/` (224 matches; summary committed when done) | after the other session's jobs (~05:00) | rerun `nohup ops/rush_resume_when_free.sh &` |

Status: `ops/status.sh`. The per-player-levers session (worktree `~/projects/rl_marking`, branch
`attack-run`) runs its own jobs on the same Mac; its `ops/status.sh` and `docs/HANDOVER.md` cover them.

## Results so far (all pre-registered unless marked)

- Compact + keeper v3 vs plain hard AI: +0.81 ± 0.19 GD (16 matches); vs mixed opponent styles
  +0.32 ± 0.08 (128).
- Gate test (style switching beats compact?): FAIL. Magnet check: FAIL (train magnet off).
- Manager PPO training collapses to compact (also at entropy 0.05). Checkpoints: `runs/manager_ai`,
  `runs/manager_ai_ent05`.
- Strength-gap test, both teams 0.65-1.0 (`runs/strength_gap/summary.md`): FAIL, compact best at
  every gap. Aniketh's 0.5-0.95 run (`origin/strength_low`, `runs/strength_gap_low/summary.md`):
  FAIL too. Compact wins clearly at equal strength; deep_block ties it when we're weaker, narrow
  when we're stronger.
- Scout (Aniketh, `origin/scouting`, `runs/readability_ai/REPORT.md`): 7-class 61% (FAIL); danger
  readout FAIL. Exploratory re-score (`manager/scout_running.py`): merging the 3 pressing styles
  into "open" + a running read over the match: 93% (83% after 30 s, 95% by 2.5 min).
- Engine facts: `press_scale` only scales how far the 2 nearest players hunt
  (`elizacontroller.cpp` ~425); the AI keeper only rushes 1v1s, its run-to-ball code is disabled
  (`goalie_default.cpp` ~175).

## Decisions

- Compact is the base shape. Team-style switching alone is not worth training.
- The manager's room to adapt is per-player levers (runner works; marking dropped), built in the
  other session.
- Training band when the manager is trained: both teams' levels per match from 0.65-1.0
  (`manager/train_ai.py --band 0.65 1.0`, logs gap vs chosen style to `matches.jsonl`). Not started.
- Sweeping: a hand-written rule on top of keeper v3 (`manager/sweep.py`), so high-line styles can
  be tested fairly.

## Next steps

1. When `runs/sweep/summary.md` exists: report to Tejas (verdict first). Q1: does sweeping cut
   goals against with no style worse by > 2 SE? Q2: with sweeping, does any style beat compact by
   > 2 SE (paired)? A PASS needs a sealed re-check on seeds 8101-8132 before use.
2. Push `ppo` when Tejas agrees (he has said push what's needed).
3. Later: train the manager on per-player levers on top of compact with `--band`, after the other
   session's runner x style results.
