# Plan: counter, press, marking to xG (+ offset, sweeper)

## Phase 1: set up (blocker)
1. `git fetch origin && git checkout -b lever-counter origin/attack-run` [1]
   - You should see: `git log --oneline -1` at or after 3e36224.
2. `python ops/diag/lever_board.py counter press marking` [1]
   - You should see three boards; counter "breaks at: open lane to a runner", press "breaks at: we
     win it back in 10 s" with "NO-HARM CHECK FAILS", marking "xG NOT MEASURED".
3. Edit `E=` in `ops/build_engine.sh` to your engine path; run it. [4.2]
   - You should see: `libgame.dylib` with a fresh time.
4. Make your inert reference: `PYTHONPATH=<shim>:upstream:. python -m manager.marking_check --inert-trace ref.npz` [2.3]
   - You should see: 2 seeds × 1,500 steps written.

## Phase 2: counter
5. Write `docs/levers/counter.md` "Hypotheses" (2-4, each with the observation that separates it);
   include the open question of the ≤ 5-back moments (brief §1). [2.2]
6. Copy `ops/diag/counter_diag2/diag.py`, run on seeds 12001-12020 (`--jobs` your cores). [2.1]
   - You should see: per-seed "N situations" and a summary with `d_their_goal_side`.
7. Build 2-3 fixes as options (proposals: trigger on numbers, no 1 s wait, keep a short outlet). [2.3]
8. Inert check each build: `--compare ref.npz out.npz` → `INERT: identical`. [2.3]
9. Screen fixes on 12021-12060; add a `board.json` entry; post the board. [2.4]
10. Pre-register the best (dated, frozen, committed), then 128 whole matches on 12101-12228. [2.5]
    - Pass / fail by brief §5.

## Phase 3: press (same steps 5-10, seeds 12301-12628)
11. Hypotheses must include: outnumbered at the ball (4.9 v 5.2), hunters leave the back
    (goal-side −0.43), and the disabled upstream team-pressure trigger (line 223). [1]

## Phase 4: marking (seeds 12701-12928)
12. Breakdown: their striker's shots / xG in 10 s, where he receives, CB A's distance from the line.
13. Whole matches: CB A (slot 2) on their striker (9) vs no order, 128 paired. [5]

## Phase 5: your two
14. Offset: xG test of the deep-striker profile (whole matches, 128). [1]
15. Sweeper: tick trace of `get_last_commands("left")` for slot 0 while `SweeperTarget` holds. [1]

## What each phase produces
- Each lever: `docs/levers/<lever>.md`, a board in `board.json`, a frozen pass mark, a whole-match
  summary with the xG verdict.

## Where the plan stops itself
- A lever whose screen moves its broken link but leans xG the wrong way: diagnose the next link
  (that is a new round), do not run whole matches.
- Three rounds with no xG lean: stop, report the last break point and cause.

## What could eat the time (seen here)
- Header edits rebuild most of the engine (minutes). Seeds with 0 moments crash the summary. numpy
  ints in JSON. A watcher that stops silently: check the process, not only the log.

## Deliberately not in it
- Overlap, real-position fix, Tejas's mindset idea, playstyles, training: Tejas's machine.
