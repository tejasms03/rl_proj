# Hand-over: manager round 2 (per-player levers), worktree `rl_marking`, branch `attack-run`

Written 2026-12-08 02:20 so another agent (Codex or a new Claude session) can take over with no
gap. Run `ops/status.sh` first: it shows what is running, progress, results and git state.

## Who and how

- Owner: Tejas. Report verdict first, then short bullets; plain words; mean ± SE over matches
  (never steps), n; 🟢/🔴 on results. Write the pass mark down (dated, committed, sha256-frozen)
  before any match.
- Commits: allowed on this branch. No Co-Authored-By / "Generated with" lines. Push to
  `origin attack-run`.
- Don't edit `docs/DECISIONS.md`; don't write team-log entries (report results to Tejas instead).
- Don't touch, build in, pip-install into or run from the main checkout `~/projects/rl_ppo`;
  another session uses it. Work only in `~/projects/rl_marking`.
- Every match: `nice -n 19`. Job limit lifted by Tejas (02:00); the main session may use 4 cores
  (`manager.sweep`), so use at most 6 jobs.
- Anything that must run after something else: put it in a detached wait-then-run script
  (nohup, `caffeinate -i -s -w <pid>`), committing its own results, so it finishes unattended.
- Python: `PYTHONPATH=<engine shim>:upstream:. ~/miniconda3/envs/grf/bin/python ...`. Shell is
  zsh (use bash scripts for long commands); macOS has no `timeout`.

## Engine shims (which engine a run uses)

The patched C++ engine is built in place: `ops/build_engine.sh` (cmake + make in
`upstream/third_party/gfootball_engine`, no install). A run picks its engine by putting a shim
folder first on PYTHONPATH:
- `ops/local/engine_base`: unpatched engine (for inert checks). Inert reference trace:
  `ops/local/inert_base.npz`. Inert check: `python -m manager.marking_check --inert-trace out.npz`
  with the new engine, then `--compare ops/local/inert_base.npz out.npz` must print
  `INERT: identical`.
- `ops/local/engine_v2`: frozen copy of the stall-breaker-v2 build (no mindset).
- `ops/local/engine_mind`: links to the live build in the worktree (current: all levers below).
- (`ops/local` is git-ignored; it holds binaries.)

## Levers built (all for either side, `env.unwrapped.<call>("left"|"right", ...)`, inert unused)

| Call | What | Check | Result |
|---|---|---|---|
| `set_marking` | player marks a named opponent | runs/marking | FAIL 🔴 (engine keeps marker near goal) |
| `set_runner` | named attacking runner | runs/attack_run | PASS 🟢 winger in behind 5.7% → 18.1% |
| `set_position_offset` | per-player formation spot, attack/defend (dx, dy) m | not yet | inert only |
| `set_mindset` | per-player mindset 0..1 (role default GK/CB 0, FB/DM .25, CM .5, AM .75, CF 1) for on/off-ball decisions | runs/mindset (whole matches), runs/situations/cb_mindset (replay) | matches: FAIL 🔴 on pass gain (too noisy); CBs stand 2.3 ± 0.9 m higher, hold ball longer |
| config `stall_breaker` | marker hunts a stalled carrier | runs/stall_v2 | FAIL 🔴 (1 freeze in 64 vs 4 off); kept OFF |

`manager/ai_env.py`: `end_stalls=True` ends frozen matches; `our_difficulty`, `their_difficulty`
(same names as on ppo).

## Running now (started by Claude, detached; logs in /private/tmp/claude-501/s/773808948379/scratchpad)

1. `manager.situation_replay cb_mindset --seeds 4801-4830 --jobs 2`: pass mark
   runs/situations/cb_mindset/PREREGISTERED.md. Commits its own result. ETA ~02:30.
2. `manager.runner_style_test --jobs 6`: 1,344 matches + sealed re-check of any winner; main
   measure xG difference. Pass marks runs/runner_style/PREREGISTERED.md. Commits and pushes.
   ETA ~06:00.
3. `finalise.sh`: after both end, retries a crashed run once (they resume from their jsonl),
   commits leftovers, pushes.

If the Mac rebooted: re-run the same commands (both resume from their jsonl), e.g.
`nohup caffeinate -i -s bash -c 'cd ~/projects/rl_marking && PYTHONPATH=ops/local/engine_mind:upstream:. nice -n 19 ~/miniconda3/envs/grf/bin/python -m manager.runner_style_test --jobs 6' > runner_style.log 2>&1 &`
then commit `runs/runner_style/summary.md` and `matches.jsonl` (`git add -f`, runs/ is ignored).
Check the pass mark hash first: `shasum -a 256 -c runs/runner_style/frozen.sha256`.

## Reporting a finished result

Read `summary.md`, check the hash, give Tejas: verdict (🟢/🔴 against the written pass mark),
the main number (mean ± SE, n), 2-4 bullets of what else moved, what it means for the plan.

## Next steps (agreed order)

1. Report situation replay and runner × style results.
2. More situations in `manager/situation_replay.py` (add to SITUATIONS: trigger, arms, measure):
   winger on the ball in their half (runner, mindset), their counter-attack (offsets, mindset),
   formation-spot check (striker attack dx -15 m -> deeper in possession). Every lever check now
   uses situation replay; whole matches only for "does it win".
3. Pressing bundle signature check (compact + press_high + higher line), then full-back profiles
   (stays home / Koundé / Cancelo / balanced, on `set_position_offset`): plan in the parent
   session's notes.
4. Then the "how to beat each style" table (their style × our answer × gap, crossed).
Report frame: round 1 = optimisation that fixed the base structure (compact); round 2 = per-player
levers for real playstyles (`docs/manager_playstyles.md`). Uncommitted marking-head draft
(`manager/marking_env.py`, `tests/test_marking_env.py`, `manager/train_ai.py` changes): leave as is.
