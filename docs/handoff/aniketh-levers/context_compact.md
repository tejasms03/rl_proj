# Context (paste as the first message of a fresh chat)

> **Superseded (2026-12-08, late): your current job is `docs/handoff/manager-v1/`.** Nothing here is to be started.


> **⏸ ON HOLD (2026-12-08 night): do not start anything in this hand-off.** It is not the latest
> version. Tejas is finishing the low block (counter from deep regains, tight marking) on his machine
> right now; your updated job comes after that, in a new version of this zip. Until then: no
> builds, no runs, no branches from this.


**Repo / branch.** Tejas's GRF football project. Start from `origin/attack-run` (the commit that adds
`docs/handoff/aniketh-levers/lever_bars.md`); your branches `lever-counter`,
`lever-marking`. Seeds 12001-12999 only.

**Project in three lines.** Patched Google Research Football 11 v 11, players run by the game AI. We
add per-player levers to the C++ engine and combine them into playstyles; a manager AI picks a style
every 10 s. The demo opponent is one human controlling one player (his team keeps the default shape).

**Why this job.** The manager chooses between gegenpress (beats a human who keeps the ball) and low
block + counter (beats one who goes long). Gegenpress (high line, press, counter from high regains) is Tejas's. Yours: the low block's counter
(deep regains) and tight marking, neither ready: `python ops/diag/lever_board.py counter marking` →
counter L1, breaks at "open lane to a runner" (+0.012 ± 0.013, 38 matches); marking L1, no guard measured.

**The job.** Bring counter and marking to **L3** (`lever_bars.md`): every link before xG 🟢 > 2 SE, guards measured
and none 🔴, replay xG not 🔴, on a pre-registered replay run (40 seeds, `"frozen"` in its spec).
xG is the style's pass mark, not the lever's. Method: breakdown → hypotheses → engine fixes (off
by default, inert) → screen → pre-register → frozen run. Parked: offset, sweeper. Full brief:
`brief.md`; steps: `plan.md`.

**Rules.** 1 every number names its file and n; 2 grep every name before writing it; 3 start reports
with "Assumptions:"; 4 label hypotheses and proposals; 5 never "no effect": name the link and cause;
6 recomputation beats the brief. Watch: wrong slots, stale engine, 0-moment seeds, numpy ints in
JSON, kick-off moments, SE over matches only, frozen pass marks, both difficulties 0.95, no
attribution lines in commits, `nice -n 19`.
