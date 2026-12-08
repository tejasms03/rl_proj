# Context (paste as the first message of a fresh chat)

**Repo / branch.** Tejas's GRF football project. Start from `origin/attack-run` (the commit that adds
`docs/handoff/aniketh-levers/lever_bars.md`); your branches `lever-counter`, `lever-press`,
`lever-marking`. Seeds 12001-12999 only.

**Project in three lines.** Patched Google Research Football 11 v 11, players run by the game AI. We
add per-player levers to the C++ engine and combine them into playstyles; a manager AI picks a style
every 10 s. The demo opponent is one human controlling one player (his team keeps the default shape).

**Why this job.** The manager chooses between gegenpress (beats a human who keeps the ball) and low
block + counter (beats one who goes long). Those need counter (from high AND deep regains), press
and tight marking, and none is ready: `python ops/diag/lever_board.py counter press marking` →
counter L1, breaks at "open lane to a runner" (+0.012 ± 0.013, 38 matches); press L1, breaks at
"won back" and fails no-harm (ours goal-side −0.43 ± 0.11, 15 matches); marking L1, no guard measured.

**The job.** Bring each to **L3** (`lever_bars.md`): every link before xG 🟢 > 2 SE, guards measured
and none 🔴, replay xG not 🔴, on a pre-registered replay run (40 seeds, `"frozen"` in its spec).
xG is the style's pass mark, not the lever's. Method: breakdown → hypotheses → engine fixes (off
by default, inert) → screen → pre-register → frozen run. Parked: offset, sweeper. Full brief:
`brief.md`; steps: `plan.md`.

**Rules.** 1 every number names its file and n; 2 grep every name before writing it; 3 start reports
with "Assumptions:"; 4 label hypotheses and proposals; 5 never "no effect": name the link and cause;
6 recomputation beats the brief. Watch: wrong slots, stale engine, 0-moment seeds, numpy ints in
JSON, kick-off moments, SE over matches only, frozen pass marks, both difficulties 0.95, no
attribution lines in commits, `nice -n 19`.
