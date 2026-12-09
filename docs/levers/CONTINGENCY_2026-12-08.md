# Contingency plan for the night runs (2026-12-08)

Runner: `ops/night_guard.sh` (started 20:15 under `caffeinate -i -s`; log `ops/local/night_guard.log`;
per-step logs `ops/local/night_<step>.log`). It replaces `ops/local/queue_night.sh` (stopped; its step 1
python kept running and the guard waits for it). Layers 1–3 below are **automatic** unless marked
"by hand". Every step resumes from its `matches.jsonl`, so no retry repeats a finished match.

Steps: (1) style vs habit screen, dribbler + quick counter, 144 matches, engine_habit4;
(2) build habits v2; (3) inert check; (4) habits v2 signature screen, 48 matches; (5) style screen vs
the v2 habits that show a signature, 72 matches each; (6) commit and push.

| # | What can go wrong | Layer 1 | Layer 2 | Layer 3 |
|---|---|---|---|---|
| 1 | A match crashes (Traceback), the step exits early | rerun the step, `--jobs 6` (resumes) | rerun with `--jobs 3` | rerun with `--jobs 1`; then skip the step, log `SKIPPED`, go on |
| 2 | A match hangs (no new match for 25 min) | kill the pool, rerun (resumes) | rerun with `--jobs 3` | `--jobs 1`, then skip and log |
| 3 | The Mac sleeps | `caffeinate -i -s` keeps it awake | if it slept anyway, the step resumes when it wakes (no lost matches) | by hand: `nohup caffeinate -i -s bash ops/night_guard.sh > ops/local/night_guard.log 2>&1 &` (skips finished steps) |
| 4 | Other GRF jobs are using the cores | wait up to 30 min for them | go on anyway (jobs are `nice 19`, so slower, not wrong) | a stall from overload is handled by row 2 |
| 5 | Engine build v2 fails | build log checked (`build exit 0`) | rebuild with `make -j 1` | skip habits v2 (steps 3–5), log `build` in skipped; step 1 results still committed |
| 6 | v2 build is not inert | compare with the habit4 trace | regenerate the trace and compare again | compare with the style1 trace; if still not identical, skip habits v2 |
| 7 | v2 habits still show no signature | step 5 runs only for the habits that pass (> 2 SE) | if none pass, step 5 is not run (nothing to test) | by hand: diagnose with the trigger-zone counts (see below) |
| 8 | Disk fills | below 5 GB: delete smoke run folders | below 5 GB: delete `runs/high_line_screen/npz` | below 2 GB: commit what exists and stop |
| 9 | `git commit` fails | remove a stale `.git` index lock (only if no git is running), retry | "nothing to commit" is logged, not an error | results stay on disk; commit by hand |
| 10 | `git push` fails | retry after 60 s | `git pull --rebase` then push | after 3 tries: committed locally, log says "push by hand" |
| 11 | The guard script itself dies | logs stop; finished matches are kept | restart by hand (row 3 command); it resumes | run single steps by hand: commands in `ops/night_guard.sh` |
| 12 | Wrong engine picked up | every command starts with `PYTHONPATH=<pinned engine>:upstream:.` | pinned copies (`ops/local/lib_habit4`, `lib_habit5`) are not changed by rebuilds | inert check (row 6) catches a changed baseline |

## How to read the outcome
- `grep -E "complete|SKIPPED|STALLED|FAILED|NOT INERT|pushed|skipped" ops/local/night_guard.log`
- Results: `runs/style_habit_screen/summary.md` (bold = beyond 2 SE), `runs/habit_check/summary.md`
  (columns crosser2 / through2: `crosses`, `through_passes`).

## Diagnosis already done for row 7 (habit_check traces, seconds per match on the ball, their side)
none / crosser / through: carrier wide in the final third 15.7 / 13.6 / 17.8 s; with a team-mate in
the box 8.5 / 5.7 / 9.3 s; a team-mate beyond our last outfield defender 33.8 / 30.8 / 33.8 s. The
trigger spots occur, so v2 removes the engine's tactical filter for those targets (hypothesis). If v2
still fails, next suspects: the pass rating threshold (`passThreshold`, `passMinimum`), or the target
not being reachable by the chosen pass type.
