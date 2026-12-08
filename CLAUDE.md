# Touchline (rl_proj): rules for Claude sessions

Patched Google Research Football, 11 v 11. Roles and folders: `docs/roles/*.md`. Decisions: `docs/DECISIONS.md` (manager) and each role's own log.

These rules are kept in sync with `CLAUDE_RULES.md` on the `team-log` branch, the copy for the other branches.

## Team log (every session, every branch)

The team keeps a live log on the `team-log` branch: who is working on what now, and everything
tried with its result. Tool: `~/teamlog.py` (set up: `git fetch origin team-log && git show
origin/team-log:teamlog.py > ~/teamlog.py && python ~/teamlog.py whoami <name>`).

1. At the start of a session, run `python ~/teamlog.py show` and tell me anything relevant to
   today's work: someone already on it, someone waiting on me, or a failed attempt at the same
   idea.
2. Before starting a new experiment or a new piece of code, run `python ~/teamlog.py search
   <2-3 key words>`. If it was tried, show me the entry before going on.
3. When the work changes, update my line: `python ~/teamlog.py now "..." --files <paths>
   --needs "..."`. Ask me before writing it.
4. When an experiment or attempt finishes (worked, failed, partial or abandoned), propose a
   `tried` entry with `--why`, `--numbers` (mean ± SE and n when there are any) and `--where`,
   and push it once I agree. Failed attempts matter most.
5. Write only my own entries. Never edit or delete anyone else's files on `team-log`, and never
   check that branch out or merge it.

## Shared standards

- Engine AI difficulty: always set both `left_team_difficulty` and `right_team_difficulty`
  (0.95 for 11 v 11 evaluations). The defaults are unequal (left 1.0, right 0.6), and difficulty
  scales every player's stats on that side.
- Run with `PYTHONPATH=upstream:.`, or the installed (older) gfootball copy is used without
  warning.
- Compare with paired seeds, and report mean ± SE over matches (never over steps). 8 seeds is
  too few: one 8-seed result (+0.75) was luck.
- Decide the pass mark before the run, and write it down with the date.
- Who owns which folder: `docs/roles/*.md`. Don't change another role's folder without asking
  them.
- Don't commit `runs/` data or large `.pt` files, unless the owner asks for a specific file
  under `models/`.
