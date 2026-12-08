# AGENTS.md (for Codex or any coding agent)

1. Read `CLAUDE.md` (project rules; they apply to every agent, not only Claude).
2. Read `docs/HANDOVER_manager.md`: Tejas's rules, what's running, results, next steps.
3. Check what's running with `ops/status.sh` before starting anything. Never stop a running job
   unless Tejas says so.
4. Run Python as `PYTHONPATH=upstream:. ~/miniconda3/envs/grf/bin/python ...` from this folder.
