# Context (paste as the first message of a fresh chat)

**Repo / branch.** Tejas's GRF football project. Start from `origin/attack-run` (at or after 3e36224);
your branches `lever-counter`, `lever-press`, `lever-marking` (+ your `lever-offset`, `duty-sweeper`).
Seeds 12001-12999 only.

**Project in three lines.** Patched Google Research Football 11 v 11, players run by the game AI. We
add per-player levers to the C++ engine; a manager AI is later trained to pick plans every 10 s on
reward xG for − xG against. It can only use levers that really move xG.

**Why this job.** Counter, press and marking move players but not xG (lever board,
`python ops/diag/lever_board.py counter press marking`): counter breaks at "open lane to a runner"
(+0.012 ± 0.013, 38 matches, `runs/situations/counter_v4/summary.md`); press breaks at "won back"
(+0.02 ± 0.05) and fails no-harm (ours goal-side −0.43 ± 0.11, 15 matches,
`ops/diag/evidence/press_diag_summary.md`); marking moves the marker 7.58 ± 0.33 m closer but xG was
never measured.

**The job.** For each: breakdown (scripts in `ops/diag/`), hypotheses written first, engine fixes
(off by default, inert-checked), screen on spare seeds, pre-register, 128 whole matches. Method:
`docs/levers/METHOD.md`. Finish offset (xG test) and sweeper (tick trace). Full brief:
`docs/handoff/aniketh-levers/brief.md`; steps: `plan.md`.

**Pass mark (proposal, Tejas's call).** xG only: counter xG for ↑ > 2 SE; press / marking xG
against ↓ > 2 SE; the other side's xG not worse by > 2 SE.

**Rules.** 1 every number names its file and n; 2 grep every name before writing it; 3 start reports
with "Assumptions:"; 4 label hypotheses and proposals; 5 never "no effect": name the link and cause;
6 recomputation beats the brief. Watch: wrong slots, stale engine, 0-moment seeds, numpy ints in
JSON, kick-off moments, SE over matches only, frozen pass marks, both difficulties 0.95, no
attribution lines in commits, `nice -n 19`.
