# Contingency rows for every unattended pipeline (ops/guardlib.sh + ops/watch.sh)

Layers are automatic unless marked "by hand". Every step resumes from its own `matches.jsonl`.
`ops/watch.sh <name>` prints each layer used as `CONT <row>.<layer>`.

| # | What can go wrong | Layer 1 | Layer 2 | Layer 3 |
|---|---|---|---|---|
| 1 | A match crashes, the step exits early | rerun, `--jobs 6` (resumes) | `--jobs 3` | `--jobs 1`; then SKIPPED, other steps go on |
| 2 | A match hangs (no new line for 25 min) | kill the pool, rerun | `--jobs 3` | `--jobs 1`, then skip |
| 3 | The Mac sleeps | `caffeinate -i -s` | the step resumes on wake | by hand: the restart command `watch.sh` prints |
| 4 | Other GRF jobs on the cores | wait up to 30 min | go on at `nice 19` | a stall from overload is row 2 |
| 5 | Engine build fails | `make -j 4` checked | `make -j 1` | skip the steps that need it |
| 6 | New engine not inert | compare with reference 1 | fresh trace, compare again | compare with reference 2; else skip |
| 7 | A gate between steps is not met | the dependent step is not run, `GATE FAIL: <why>` logged | the rest goes on | by hand: next idea in the hand-over |
| 8 | Disk < 5 GB | delete smoke folders | delete old match files | < 2 GB: commit what exists, stop |
| 9 | `git commit` fails | remove a stale index lock (only if no git runs), retry | "nothing to commit" logged | commit by hand |
| 10 | `git push` fails | retry after 60 s | `pull --rebase`, push | committed locally: push by hand |
| 11 | The guard itself dies | finished matches kept | restart by hand (resumes) | run single steps by hand from the guard file |
| 12 | Wrong engine imported | every command `PYTHONPATH=<pin>:upstream:.` | pins are copies, rebuilds don't touch them | the inert check (row 6) catches a changed baseline |
