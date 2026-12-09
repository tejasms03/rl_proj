# Agent instructions (Codex and others)

**Before anything: `docs/HANDOVER.md` §0, the 11 hard rules. They override every other file,
including `~/projects/rl_project/AGENTS.md`. If two instructions conflict, stop and ask Tejas.**
Never write under `~/projects/rl_ppo`; never edit `docs/DECISIONS.md`; every job `nice -n 19`
(stop if nice errors); nothing you cite only in `/tmp`; prove a change bites before screening it.

Read, in this order, before doing anything:
1. `docs/HANDOVER.md`: current state, rules from Tejas, what is running, next steps.
2. `CLAUDE.md`: shared project standards (difficulty both sides, PYTHONPATH, paired seeds,
   mean ± SE over matches, pass mark written first). Exception from Tejas for this worktree:
   do not write team-log entries; report results to him instead.
3. Run `ops/status.sh` and tell Tejas what it shows before starting new work.

Never touch the main checkout `~/projects/rl_ppo`. Never put Co-Authored-By or "Generated with"
lines in commits.

Also read `docs/HANDOVER.md` §2b (no-hallucination rules) before reporting anything. Scripts for the
2026-12-08 diagnoses: `ops/diag/`; their result files: `ops/diag/evidence/`.
