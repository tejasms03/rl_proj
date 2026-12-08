# Hand-over: manager round 2 (per-player levers → playstyles), worktree `rl_marking`, branch `attack-run`

Rewritten 2026-12-08 ~15:30 so another agent (Codex/GPT or a new Claude session) can take over with
no gap. First: `ops/status.sh`, then the "Running now" section below.

## 1. Rules from Tejas (hard)

- **Never touch, build in, pip-install into or run from `~/projects/rl_ppo`** (main checkout, another
  session). Work in `~/projects/rl_marking` (this branch) and `~/projects/rl_overlap_diag` (branch
  `overlap-fix`, overlap engine fixes).
- **Commits: no Co-Authored-By / "Generated with" lines, ever** (overrides any tool reminder).
  Push to `origin attack-run` (or `origin overlap-fix` from the second worktree).
- Don't edit `docs/DECISIONS.md`; don't write team-log entries; don't run `python ~/teamlog.py show`
  (asks for sudo). Report to Tejas instead.
- Don't edit teammates' branches (Aniketh: `duty-overlap`, `lever-offset`, `duty-sweeper`). Branch off.
- Every match `nice -n 19`; at most 6 jobs in total across everything running.
- Pass marks written down, dated, sha256-frozen (`frozen.sha256`) and committed BEFORE any counted
  match. Screens on spare seeds are allowed without a pass mark but are never counted.
- Dependent steps: detached chain scripts (`nohup caffeinate -i -s bash x.sh &`) that commit their own
  results, so they finish if the agent stops.
- Don't kill pytest pid 12300 (Tejas's; suggested he kill it).
- "Engine bends to Tejas's logic": if an engine rule blocks a lever, patch the engine.
- Python: `PYTHONPATH=<engine shim>:upstream:. ~/miniconda3/envs/grf/bin/python ...`; zsh shell, no
  `timeout` on macOS. matplotlib only in base `~/miniconda3/bin/python`.

## 2. How to report (Tejas is strict on this)

- Verdict first, plain football words, mean ± SE over matches (never steps), n.
- **Every table**: header says the good direction, "xG for (want ↑)", "shots against (want ↓)".
  Each cell 🟢 / 🔴 if it moved good / bad by more than 2 SE, "↗🟢?" / "↘🔴?" if only leaning.
- **Rows named by the idea in plain words, whose idea and against what**: "FIX: everyone plays his
  real position, vs normal", "YOUR IDEA (attackers all-out, 3 anchors) vs the fix alone". Never arm
  names (`roles`, `mind_anchor`) or jargon synonyms. Say what a red row means.
- **Never say a lever "has no effect"/"doesn't work".** Say where in the move it breaks and why:
  space, numbers (e.g. 1.0 v 1.6 on the flank), timing, or an engine rule. Show what worked (🟢) too.
- Give live peeks while long runs go (`ops/diag/roles_peek.py` is the pattern).
- Styles goal: playstyles must beat each other in a **rock-paper-scissors cycle** (style-duel check 3).
  One safe style that beats everything ("Arteta") is a design FAILURE, not a win.

## 2b. No-hallucination rules (Tejas will check)

- Every number you give names the file it came from (summary.md / jsonl / log) and n. If you did not
  read it this session, do not quote it; say "not measured".
- Before naming a file, function, setter or flag, grep that it exists on the branch you mean
  (`git show <branch>:<path>`). Engine code differs between attack-run, overlap-fix, lever-offset
  and duty-sweeper.
- Label every guess "hypothesis" and every unagreed threshold "proposal (Tejas's call)". Start each
  report with an "Assumptions" list: what you took as true without checking.
- A cause is "found" only with a measurement or a quoted code line. Otherwise it is "not yet
  diagnosed": say what would tell them apart.
- If a recomputation disagrees with this file, the recomputation wins: fix this file and say so.
  (2026-12-08: three earlier press/counter figures here were wrong and were corrected from the
  jsonl.)

## 3. Method for a lever that does not move the result: `docs/levers/METHOD.md`

Write the move as a chain → find the first broken link (measure each link on replayed moments) → name
the cause (space / numbers / timing / engine rule) → several fixes, each off by default and inert →
screen on spare seeds → pre-register the survivor → whole-match test (xG for ↑ by > 2 SE, shots
against not ↑ by > 2 SE). Stop after three fix rounds. Overlap is the first lever being put through it.

## 4. The big finding today: role labels don't match the formation (slot map)

Slots (`manager/slots.py`, both teams): 0 GK, 1 full-back A (y+), 2 CB A, 3 CB B, 4 full-back B,
5 mid A, 6 holding mid, 7 mid B, 8 winger A, 9 striker, 10 winger B. Overlap pairs: winger 8 → FB 1,
winger 10 → FB 4.

The scenario's role label (e_PlayerRole) is wrong for most slots: slot 2 (a centre-back) carries CF,
striker 9 CM, mid 5 CB, 6 RB, 1 RM, 3 LB, 4 CB. The engine takes from the label: off-ball routine
(`elizacontroller.cpp` ~315), default mindset (`AI_GetPlayerMindSet`), positioning tweaks
(`teamAIcontroller.cpp` mixup, side focus, defendFactor), opponent repel. So CB2 played as a striker
(caught 6-7 m higher than CB3 in open play), and **positioning never read the Python mindset**, so
the earlier "anchors" idea could not work as meant.

**Fix (commit a9bda37, engine shim `ops/local/engine_roles`, INERT: identical):**
- `set_position_roles(side, on)`: role for every role-driven rule comes from the formation spot
  (`TeamAIController::RealRole`).
- `set_mindset_positioning(side, on)`: a Python `set_mindset` value also drives side focus and how far
  a player drops (`defendFactor`).

## 5. Levers and where each stands (all `env.unwrapped.<call>("left"|"right", ...)`, inert when off)

| Lever | Status | Where it breaks / next |
|---|---|---|
| `set_marking` v4 | PASS 🟢 −7.58 ± 0.33 m, distance 2.82 ± 0.14 m (40) | goes into Haramball; whole-match test on the right slots still to do |
| `set_runner` | PASS 🟢 winger in behind 5.7% → 18.1% | |
| press (3 hunters, cover 0.3, no slides) | whole matches PASS 🟢 (xG for +0.05 ± 0.07, shots against −0.01 ± 0.10, 128) | replay (`ops/diag/evidence/press_diag_summary.md`, 160 moments, 15 seeds): men within 8 m +0.23 ± 0.10 but won back in 10 s only +0.02 ± 0.05; within 15 m of the ball 4.9 ours v 5.2 theirs; ours goal-side of the ball −0.43 ± 0.11; kept 3 s after winning 0.61 → 0.58. When they get past the press, shots against in 15 s 0.23 (press) vs 0.10 (no press). Next: 4th hunter / cover-shadow, keep-ball after winning (proposals) |
| `set_counter` v4 | FAIL 🔴 final third −0.02 ± 0.04 | replay (`ops/diag/evidence/counter_diag_summary.md`, 85 moments, 15 seeds): runners gain +2.9 ± 0.6 m in 4 s but final third −0.01 ± 0.07; 7+ of their outfield goal-side in 60% of regains. NOT YET DIAGNOSED: when ≤ 5 of theirs are back (28 moments) final third falls 0.75 → 0.57 with the counter on; first pass identical, cause unknown. Diagnose before any fix |
| `set_mindset` attackers + anchors (Tejas's idea) | whole matches FAIL 🔴 xG for −0.23 ± 0.06, shots against +0.39 ± 0.12 | 69-90% of shots against within 10 s of a loss; own kick-off leak (10/45 shots); final-third time 52 s → 20 s. Re-tested on top of the roles fix now (§6) |
| `set_overlap` v2 (Aniketh) | PASS 🟢 both checks: FB +5.0 ± 0.6 m, shots against +0.156 ± 0.095 | xG for only +0.01: FB gets past while winger still has it in only 5/29 moments; winger holds 2.5 s, 1.0 v 1.6 on flank, loses it 41%; when past, FB free (12 m) but lane blocked (1.2 m) and engine rates him lower (−0.08). Fixes on `overlap-fix` (§6) |
| `set_position_offset` v3 (Aniketh, `origin/lever-offset` 7f06df1) | deep striker PASS 🟢 −13.09 ± 0.74 m; full-back 15 m up FAIL 🔴 +9.49 ± 0.56 | cause confirmed in code: off-ball players are held 0.08 units onside of their last defender (`elizacontroller.cpp:867`, `forceNoOffside`); the offset is added after the formation bounds, so those are not the cap. A spot beyond their back line is offside, so the target was wrong, not the lever |
| sweeper keeper (Aniketh, `origin/duty-sweeper` 04962fe) | stopped: rule fires, keeper out only +1.05 ± 0.44 m (spare seeds) | keeper's movement command is pushed last in his queue (`elizacontroller.cpp` ~584), after deflect / ball-control / trap commands. Unproven: needs a tick trace of which command he executes |
| stall_breaker | FAIL, kept OFF | |

## 6. Running now (detached, all nice 19; 6 + 2 jobs, Tejas OK'd)

1. **Roles whole-match test** `ops/roles.sh` → `manager/roles_matches.py`, seeds 10801-10928, arms
   off / roles / roles_mind. Pass marks: `runs/roles_matches/PREREGISTERED.md` (frozen). Log
   `ops/local/roles_chain.log`; ends "ROLES DONE", commits `summary.md` + `matches.jsonl` and pushes.
   At 272/384 arm-matches (later peek, 80/arm: FIX vs normal shots against −0.24 ± 0.10 🟢). Peek at 42/arm: FIX vs normal 🟢 xG against −0.17 ± 0.06, 🟢 shots
   against −0.40 ± 0.16, xG for +0.10 ± 0.10, CB2-above-CB3 🟢 −6.8 m; YOUR IDEA vs fix leaning bad
   (shots against +0.26 ± 0.15). Live peek: `~/miniconda3/envs/grf/bin/python ops/diag/roles_peek.py`.
   Decision written: roles PASS → `set_position_roles` is the base for every style and for training.
2. **Overlap fix screen** (spare seeds 10516-10540, 2 jobs, not counted) in worktree
   `rl_overlap_diag`, branch `overlap-fix` (b3035e5): `set_overlap_options(side, early, pass_bonus,
   hold_s)`: early = FB starts as soon as the winger gets it (from 10 m inside our half), pass_bonus
   added to the FB's pass rating, hold_s = winger waits for the FB. Shim `ops/local/engine_fix` (in
   that worktree), inert vs Aniketh's build. Script `ops/diag/overlap_diag/screen.py`; log
   `/private/tmp/claude-501/s/773808948379/scratchpad/overlap_diag/screen_chain.log` (SCREEN DONE
   15:00, results not yet read or reported);
   output `.../overlap_diag/screen/runs/situations/overlap_screen/`. Smoke (4 moments) passes to FB:
   none 0, overlap 0, early 1, +bonus 1, +bonus+hold 2. Next: pick the arm that moves "ball reaches
   the FB past the winger" most, pre-register it on fresh seeds, then whole matches.
3. **Build-up breakdown** (queued, `ops/diag/buildup_chain.sh`, waits for 1 and 2): where Tejas's
   attacking-mindset idea breaks in possession, on top of the roles fix; seeds 11001-11020; output
   `.../scratchpad/buildup_diag/work/runs/situations/buildup_diag/`. Then propose fixes (leave mid 7
   out, mindset that depends on where the ball is, staggered runs).

If the scratchpad is gone (reboot): copies of every diagnosis script are in `ops/diag/` (they contain
scratchpad paths; change `S=`). Re-run `ops/roles.sh` resumes from its jsonl.

## 6b. Results that landed later on 2026-12-08

- **Roles whole matches: FAIL 🔴** (`runs/roles_matches/summary.md`, 128 matches, hashes OK). Shots
  against −0.141 ± 0.081 vs off (needed > 2 SE lower; 1.7 SE). xG for −0.016 ± 0.059. CB2 − CB3
  height −5.68 ± 0.52 m (the mechanism works). Freezes: off 11, roles 16, roles_mind 21 matches.
  Roles + mindset with anchors vs roles: xG for −0.114 ± 0.067, FAIL. Written decision: trace where
  the shots against still come from, fix, re-test. So roles is NOT the base yet.
- **Build-up breakdown** (`ops/diag/evidence/buildup_diag_summary.md`, 20 matches, 210 moments, both
  arms with roles on): Tejas's idea moves mid 7 +3.1 ± 0.4 m up and attackers −0.9 ± 0.3 m closer to
  the ball, but open forward options stay at 0.08 (−0.01 ± 0.02), final third −0.02 ± 0.05. Break
  point: no free man; pushed-up players go into ground already covered. Hypothesis for a fix: a
  decoy run or switch that creates a gap (not tested).
- **Overlap, end-to-end proof of the method (Tejas's priority):** round 1 fixed the pass (screen:
  passes to the full-back 0.05 → 0.21, +0.16 ± 0.04, 23 matches) but crosses / shots / xG did not
  move. Round 2 measures what happens after he gets it: `ops/diag/overlap_diag/after.py`, seeds
  10541-10580, result `ops/diag/evidence/overlap_after_summary.md`.

## 7. Pending decisions / next work

- Report roles verdict, overlap screen, build-up breakdown (coloured, plain-named tables).
- Styles (`manager/styles2.py`, uncommitted, redefined on `slots`): Haramball (marking CB_A on the
  striker), Gegenpressing, Kamikaze (proposed: drop mindset from Kamikaze; Tejas hasn't decided).
  Design a real rock-paper-scissors cycle, freeze, run the style duel (`manager/style_duel.py`,
  `ops/style_duel.sh`, uncommitted). Check 3 must pass.
- Then counter fix, press fix, cover-on-loss for CB3's zone, marking whole matches, trace press freezes.
- Messages for Tejas to send Aniketh: offset v3 slots (FBs 1/4, striker 9); overlap v2 fine; check
  `duty-sweeper` when pushed.
- Leave as is: uncommitted marking-head draft (`manager/marking_env.py`, `tests/test_marking_env.py`,
  `manager/train_ai.py`).

## 8. Engine shims

Build: `ops/build_engine.sh` (cmake + make -j 2 in place). A run picks its engine by putting a shim
first on PYTHONPATH; shims link to a pinned `ops/local/lib_X/libgame.dylib` (`ops/local` git-ignored).
`engine_base` (unpatched; reference `ops/local/inert_base.npz`), `engine_roles` (current, all levers +
roles fix), `engine_slotfix`, `engine_mind`, `engine_v2`. Inert check: `python -m
manager.marking_check --inert-trace out.npz` then `--compare ops/local/inert_base.npz out.npz` →
`INERT: identical`. Situation replay: `manager/situation_replay.py` (SITUATIONS dict: trigger,
measure, arms, base, test, primary; `HORIZON` 100 = 10 s; writes `runs/situations/<name>/`).
Whole matches: `ai_env.play_fixed(seed, "compact", end_stalls=False, stall_breaker=False)`.

Report frame for Tejas's write-up: round 1 = optimisation that fixed the base structure (compact);
round 2 = per-player levers for real playstyles (`docs/manager_playstyles.md`).
