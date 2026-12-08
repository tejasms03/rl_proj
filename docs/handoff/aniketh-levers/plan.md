# Plan: counter, press, marking to L3 (lever ready)

Ready = L3 on the ladder in `lever_bars.md`: chain 🟢, guards measured and none 🔴, replay xG not
🔴, on a pre-registered replay run. Print `python ops/diag/lever_board.py <name>` after every run.

## Phase 1: set up (blocker)
1. `git fetch origin && git checkout -b lever-counter origin/attack-run` [1]
   - You should see: `git log --oneline -1` is the commit that adds `docs/handoff/aniketh-levers/lever_bars.md`.
2. `python ops/diag/lever_board.py counter press marking` [1]
   - You should see: counter `READINESS: L1 of 3` breaking at "open lane to a runner"; press L1
     breaking at "we win it back in 10 s" with "NO-HARM CHECK FAILS"; marking L1 with "no no-harm
     check was measured".
3. Edit `E=` in `ops/build_engine.sh` to your engine path; run it. [4.2]
   - You should see: `libgame.dylib` with a fresh time.
4. Make your inert reference: `PYTHONPATH=<shim>:upstream:. python -m manager.marking_check --inert-trace ref.npz` [2.3]
   - You should see: 2 seeds × 1,500 steps written.

## Phase 2: counter (both regain heights)
5. Write `docs/levers/counter.md` "Hypotheses" (2-4, each with the observation that separates it);
   include the open question of the ≤ 5-back moments (brief §1). [2.2]
6. Copy `ops/diag/counter_diag2/diag.py`, run on seeds 12001-12020 (`--jobs` your cores). [2.1]
   - You should see: per-seed "N situations" and a summary with `d_their_goal_side`.
7. Add a second trigger for regains in their half (copy `trigger` in `manager/situation_counter.py`
   with `o["ball"][0] > 0.0`, as a new SITUATION name); run the breakdown for it too. [1]
   - You should see: moments > 0 on most seeds; if a seed has 0, do not use it for the smoke test.
8. Build 2-3 fixes as options (proposals: trigger on numbers, no 1 s wait, keep a short outlet). [2.3]
9. Inert check each build: `--compare ref.npz out.npz` → `INERT: identical`. [2.3]
10. Screen fixes on 12021-12060 for both triggers; add two `board.json` entries; post both boards. [2.4]
11. Pre-register the best (dated, frozen, committed), run 40 seeds 12101-12140, add `"frozen"` to
    both specs; post the boards. [2.5]
    - Ready: both boards print `L3 of 3`.

## Phase 3: press (same steps 5-11 for one trigger, seeds 12301-12440)
12. Hypotheses must include: outnumbered at the ball (4.9 v 5.2), hunters leave the back
    (goal-side −0.43), and the disabled upstream team-pressure trigger (line 223). [1]
13. Do not build a high line; Tejas is. When he says it has landed, re-run the frozen run with it.

## Phase 4: marking (seeds 12701-12840)
14. Extend the marking spec's links (their striker receives less, shoots less) and guards (their xG
    in 10 s, space behind our line, marker out of the line); measure them on CB A (slot 2) on their
    striker (their slot 9), moments when their ball goes long or wide toward our box. [5]
15. Same screen → pre-register → frozen run → board as steps 10-11.

## What each phase produces
- Each lever: `docs/levers/<lever>.md`, its board spec(s) in `board.json` with `"frozen"`, a frozen
  replay summary, and the board printed at L3 or stopped with the named break point.

## Where the plan stops itself
- Three fix rounds without the broken link going 🟢: stop, report the last break point and cause.
- A fix that turns a guard or replay xG 🔴: that fix is out, even if the chain moves.

## What could eat the time (seen here)
- Header edits rebuild most of the engine (minutes). Seeds with 0 moments crash the summary. numpy
  ints in JSON. A watcher that stops silently: check the process, not only the log.

## Deliberately not in it
- Your offset and sweeper (parked). Whole-match xG tests per lever (the style does those).
- High line, overlap, playstyles, human-habit opponents, training: Tejas's machine.
