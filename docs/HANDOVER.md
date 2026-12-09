# Hand-over: manager round 2 (per-player levers → playstyles), worktree `rl_marking`, branch `attack-run`

Rewritten 2026-12-08 ~20:20 so another agent (Codex/GPT or a new Claude session) can take over with
no gap. First: `tail -20 ops/local/night_guard.log`, then §6 "Running now", then §5 "Where things stand".
Older lever-by-lever detail (overlap, roles, offset, sweeper, build-up) is in git history of this file
(commit cd03379 and earlier) and `docs/levers/board.json`.

## 0. HARD RULES: read before anything. Any break = stop and tell Tejas. These override every other file.

Written 2026-12-08 after an agent broke rules 1, 2 and 4 by following an older, conflicting file.

1. **Never write anything under `~/projects/rl_ppo`.** No edits, no new files, no builds, no runs
   from there, no git commands that change it. Read-only at most.
2. **Never edit `docs/DECISIONS.md` in any checkout**, whatever another AGENTS.md says. Put decisions
   in your report to Tejas and in your own hand-off folder; he records what he approves.
3. **If two instructions conflict, stop and ask Tejas.** Do not pick one. (`rl_project/AGENTS.md`
   asked for DECISIONS rows; this file forbids them: that is exactly such a conflict.)
4. **Every match at low priority, checked.** Start jobs with `nice -n 19`. If the output shows
   `setpriority: Operation not permitted` (or any nice error), stop the job at once and tell Tejas.
   Total GRF jobs across all sessions ≤ 6: run `pgrep -fl "gfootball|manager\.|mappo\."` first.
5. **Never kill or stop a job you did not start.** Never stop your own without telling him.
6. **Nothing you will cite lives only in `/tmp` or a scratch folder.** Engines: pin under
   `ops/local/engine_<name>/` in your own checkout (on Tejas's Mac: `~/projects/rl_marking`), a folder
   of symlinks + a copied library, never the live build. Data and
   scripts: under your hand-off folder. Copy before you report.
7. **Before any screen, prove the change bites.** Smoke 1-2 matches and show, from a log or a count,
   that the change alters the engine's decision in a real share of cases. A bonus added after the
   engine's filters (`tacticalImprovementThreshold`, `passThreshold`, `passMinimum` in
   `elizacontroller.cpp`) never reaches the players those filters drop: this broke crosser v1/v2
   and an agent's "pass preference" (5 of 564 replays changed). A change that does not bite is not a
   test of the idea; say so instead of reporting a result.
8. **Name one primary measure before a screen.** Others are secondary. With many measures, one
   result past 2 SE can be luck: say how many comparisons were made.
9. **Commits:** only when Tejas asks; branch `attack-run` (or your own branch); never Co-Authored-By
   or "Generated with" lines; never on a teammate's branch.
10. **Pass marks:** written, agreed by Tejas, dated, sha256-frozen and committed before any counted
    match. Screens use spare seeds, say "screen", and are never counted.
11. **Report format (strict):** verdict first; plain football words; tables with "(want ↑/↓)" in the
    header and 🟢/🔴 beyond 2 SE, ↗🟢?/↘🔴? leaning, ⚪ within 0.5 SE; mean ± SE over matches with n;
    every number names its file; guesses labelled "hypothesis"; never "no effect": say where the
    move breaks and why. Live "N of M done" counts for every run.


**Unattended runs (2026-12-08):** pipelines are `ops/<name>_guard.sh` built on `ops/guardlib.sh` (3 automatic
fallback layers per failure, rows in `ops/pipelines/CONTINGENCY.md`); watch any of them with
`bash ops/watch.sh <name> --live` (`bash ops/watch.sh` lists them). Fallbacks used show as `CONT <row>.<layer>`.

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

## 4b. Direction since 2026-12-08 afternoon (agreed with Tejas)

- **Fix the styles, and a lever only as far as a style needs it.** Lever "ready" = L3 on the lever board
  (`ops/diag/lever_board.py`): every link of its chain before xG 🟢, no-harm guards measured and none
  🔴, replay xG not 🔴, all on a pre-registered frozen run. xG is a style's pass mark.
- **The demo opponent is one human** controlling their ball carrier; their other players keep the
  engine's default shape. So opponents differ only in **on-ball habits** (engine on-ball styles 3–8,
  `set_on_ball_style("right", p, name)` for p 1..10). Test styles against habits, not the plain AI.
- **Styles:** gegenpress (answers a human who keeps the ball), low block + counter (answers one who
  goes long / plays behind us), default. Whether three are enough is an open question being tested
  (§5, §7); Tejas asked, it is not decided. Do not start a fourth style without asking him.
- **Dropped:** roles, mindset, build-up, offset full-back, sweeper, counter from high regains. **Parked:**
  offside trap and a through-ball defence (for the human-UI work); manager redesign to event-triggered
  decisions with a minimum gap (after the styles).
- **Moment policies** (small RL policies that take a few players for a few seconds, residual over the
  AI) are handed to Rolando: `docs/handoff/moment-policies/` (commit 841f193), contract
  `docs/policies/CONTRACT.md`, `manager/policy_contract.py`, `tests/test_policy_contract.py` (3 pass,
  1 strict xfail until the mid-match handover exists).
- **Aniketh's hand-off `docs/handoff/aniketh-levers/` is ON HOLD** (banner in every file); his next
  job is Tejas's call.

## 5. Where things stand (all numbers: paired by seed, mean ± SE over matches, n; file named)

**Gegenpress** = own-half dial 0.30 / 0.35 + `set_high_line(65, 0.25, 22)` (released in our third)
+ `set_press(3, 50, 10)`, cover 0.3, slides off. Engine `ops/local/engine_style1`.
- Pass mark 1 **PASS** (`runs/gegenpress_test/summary.md`, 40 seeds 10761-10800, vs default):
  back line +7.97 ± 1.16 m, regains in their half +7.68 ± 1.05, team length −3.50 ± 0.36 m, xG
  against −0.377 ± 0.118, xG for +0.178 ± 0.142; reported gd +0.45 ± 0.28, won back in 10 s
  +0.015 ± 0.018 (flat: the open press problem, hypothesis = the engine's tackle decision).
- Pass mark 2 "(a) only": gain over default vs short passer +0.906 ± 0.205, vs long ball
  +0.778 ± 0.166, difference +0.129 ± 0.292 (no cycle against default); control −0.089 ± 0.169.

**Low block + counter** = own-half 0.95, defence depth 0.45 + `set_marking("left", 2, 9)` +
`set_counter` on 8, 9, 10 (4 s) + `set_position_offset(s, defend=(15, 0))` on 8, 9, 10 (the
"outlets"; the diagnosis: in the deep block the front three stood ~4 m ahead of the ball at a regain vs
~21 m in default; 25 m backfired: `runs/low_block_screen/summary.md`).
- Pass mark 3 **FAIL** (`runs/low_block_test/summary.md`, 40 seeds 10905-10944, vs default) on one
  check only: front three's lead −8.79 ± 0.57 m. **Design mistake (ours):** that check compared with
  default; it should compare with the deep block without outlets. The frozen verdict stands; a
  corrected check needs a new pre-registration (Tejas's call). Other checks: xG against −0.601 ± 0.109
  🟢, xG for −0.090 ± 0.126 🟢, back line −8.43 ± 0.68 m 🟢; reported gd **+0.825 ± 0.208**.
- Pass mark 4 (cycle vs gegenpress, 40 seeds 10945-10984) **FAIL**, leaning: edge vs long ball minus
  edge vs short passer +0.292 ± 0.182 (1.6 SE). Edge vs short passer −0.254 ± 0.143 (gegenpress
  leans better), vs long ball +0.038 ± 0.153. Control +0.243 ± 0.160.

**Habit opponents** (`manager/habit_check.py`, `runs/habit_check/summary.md`, 24 seeds 10731-10754,
their side vs no habit; engine `ops/local/engine_habit4`, inert vs style1):
- short passer (pull 0.6): pass length −1.55 ± 0.37 m; long ball (0.2): +1.36 ± 0.46 m.
- dribbler: carry per possession +11.70 ± 1.18 m, passes per possession −0.220 ± 0.036 🟢.
- quick counter: forward share within 5 s of a regain +0.131 ± 0.043 🟢.
- crosser: crosses −0.25 ± 0.31; through ball: passes behind our line +0.04 ± 0.52 (no signature
  yet). Trigger spots do occur (wide with a mate in the box ~8.5 s per match; a mate beyond our last
  defender ~34 s); v2 is in the night run (§6).

## 6. Running now (detached; `ops/night_guard.sh`, caffeinate, nice 19, ≤ 6 jobs)

Contingency layers for every failure: `docs/levers/CONTINGENCY_2026-12-08.md`. Steps:
1. Style vs habit screen (`manager/style_habit_screen.py`, spare seeds 11101-11124, counts nothing):
   default / gegen / lowblock vs dribbler and quick counter → `runs/style_habit_screen/summary.md`.
2. Build habits v2 (crosser / through ball: target no longer dropped by the engine's tactical filter,
   weight 0.6), pin `ops/local/engine_habit5`, inert check.
3. Signature screen `crosser2`, `through2`.
4. Style screen vs the v2 habits that pass.
5. Commit + push to `attack-run`. Check: `grep -E "complete|SKIPPED|FAILED|pushed" ops/local/night_guard.log`.

## 7. Next work and pending decisions (Tejas's)

- Read the night results: per habit, does at least one style beat default (> 2 SE)? Does low block beat
  gegenpress against quick counter / through ball (where the cycle should show)?
- Pre-register a counted cycle test against the habits where the screen shows a split (Tejas approves
  pass marks first; give him the exact list to agree).
- Corrected low-block check (front lead vs deep block without outlets): needs his approval.
- Open lever problem: the press does not win the ball (won back 10 s flat); handed to Rolando as a
  hunter policy.
- Aniketh's next job; report section update (`docs/handoff/report-manager/`).

## 8. Engine shims and tools

Build in place: `cd upstream/third_party/gfootball_engine && nice -n 19 make -j 2`. Pin a build: copy
`libgame.dylib` to `ops/local/lib_X/` and make `ops/local/engine_X/gfootball_engine/` a folder of
symlinks (copy `engine_habit4`'s links, point `libgame.dylib` at the new copy). Current pins:
`engine_style1` (gegenpress + low block tests), `engine_habit4` (habits 5–8 v1), `engine_habit5`
(v2, made by the night run). Inert check: `PYTHONPATH=ops/local/engine_X:upstream:. python -m
manager.marking_check --inert-trace ops/local/inert_X.npz`, then `--compare ops/local/inert_<previous>.npz
ops/local/inert_X.npz` → `INERT: identical`.

Whole-match runner pattern: `manager/engine_styles.py` `play(name, seed, out_dir)` with
`OutfieldEnv.reset` monkeypatched to call setters on `self._env.unwrapped` (see
`manager/low_block_test.py` `_run`). Measures: `manager.probe_report.side_metrics`,
`manager.high_line_check.measure` / `press_measures`, `manager.habit_check.habit_measures`.
Pre-registration format: `runs/<test>/PREREGISTERED.md` + `frozen.sha256`, committed with `git add -f`
before any counted match. Hand-off packages: `docs/handoff/<job>/` (brief, context_compact, plan) +
zip in `runs/handoff/`.
