# Brief: make three levers move xG (Aniketh), written 2026-12-08 ~17:50

## 0. The job in one paragraph

Three engine levers do what they say (players move) but do not yet change xG: **counter-attack
runs, the press, and tight marking**. For each: find where the move breaks and why, build fixes in
the engine (each off by default and inert), screen them on spare seeds, write a pass mark down, then
test the best one in whole matches. **The only pass mark is xG**: xG for up by more than 2 SE for
the counter; xG against down by more than 2 SE for press and marking, and in every case the other
side's xG must not get worse by more than 2 SE. Every other number is diagnosis: it says WHERE the
move breaks, never whether it passes. A clear negative is a valid result only if it names where the
move breaks and why (space, numbers, timing, or an engine rule, with the code line). Also finish
your own two: position offset (xG test) and sweeper (the tick trace). Tejas's machine keeps the
overlap, the real-position fix, Tejas's mindset idea, playstyles and training: do not touch those.

## 1. Background you need

**Project.** Patched Google Research Football (GRF), 11 v 11; the game's own AI runs the players. We
add per-player "levers" to the C++ engine (`upstream/third_party/gfootball_engine/`), called from
Python as `env.unwrapped.<call>("left", ...)`. A manager AI is later trained to pick, every 10 s,
which plan to use (`manager/train_ai.py`, reward = xG for − xG against per 10 s). It can only pick
between plans that really work, so a lever that does not move xG is worth nothing to it.

**Branch.** Start from `origin/attack-run` at or after commit 3e36224 (it has the lever board).
Work on your own branches: `lever-counter`, `lever-press`, `lever-marking`; your existing
`lever-offset` and `duty-sweeper` stay yours.

**Slot map (`manager/slots.py`, same for both teams).** 0 GK, 1 full-back A, 2 centre-back A,
3 centre-back B, 4 full-back B, 5 mid A, 6 holding mid, 7 mid B, 8 winger A, 9 striker, 10 winger B.
The scenario's role labels do not match these (slot 2 is labelled CF, 9 CM, 5 CB); always use slots.

**Method.** `docs/levers/METHOD.md`: write the move as a chain of links → measure each link on
replayed moments (`manager/situation_replay.py`) → the first link that does not move is the break
point → name the cause → several fixes → screen → pre-register → whole matches. Stop after three
fix rounds per lever.

**Lever board.** `python ops/diag/lever_board.py <name>` prints, from a result file, a progress bar
(links working in order, where it breaks), the xG verdict, and a no-harm line. Specs:
`docs/levers/board.json` (entries `counter`, `press`, `marking` exist; add one per new result).
Every number it prints is read from the file; post its output in every report.

### What is known, lever by lever (every number names its file)

**Counter** (`set_counter(side, player, window_s)`; engine `TeamAIController::CounterTarget`,
`teamAIcontroller.cpp` line 1465 on attack-run). Runs start 1 s after we win the ball
(`hold_ms = 1000`, line 1473), wait 2 m onside, sprint in behind once the ball moves forward
(> 5 m/s), aim at the widest gap in their back line. Board `counter`
(`runs/situations/counter_v4/summary.md`, 38 matches): runners forward +3.29 ± 0.23 m 🟢, a runner
in behind +0.048 ± 0.017 🟢, **open lane to a runner +0.012 ± 0.013 (break point)**, final third
−0.021 ± 0.036, xG −0.001 ± 0.008 ⚪. Breakdown (`ops/diag/evidence/counter_diag_summary.md` and
`counter_diag_situations.jsonl`, 85 moments, 15 seeds): 7 or more of their outfield players were
goal-side of the ball in 60% of regains. Open question, NOT diagnosed: in the 28 moments (14 seeds)
with 5 or fewer of theirs back, reaching their final third fell from 0.75 to 0.57 with the counter
on; the first pass was identical in both arms; lost-in-15 s 0.61 → 0.68. 28 moments is small.

**Press** (`set_press(side, chasers, line_m, push_m)`, `set_press_cover(side, shift)`,
`set_press_slide(side, on)`, `set_press_window(side, window_s)`; engine
`TeamAIController::PressRank`, line 1629). Whole matches (`runs/slotfix_matches/summary.md`, 128):
PASS 🟢 on its old mark (xG for +0.053 ± 0.070, shots against −0.008 ± 0.095) but no gain. Board
`press` (`ops/diag/evidence/press_diag_summary.md`, 160 moments, 15 seeds): ours within 8 m
+0.23 ± 0.10 🟢, **won back in 10 s +0.02 ± 0.05 (break point)**, kept 3 s ⚪, xG against ⚪;
**no-harm FAILS: ours goal-side of the ball −0.43 ± 0.11 🔴**. Within 15 m of the ball 1.5 s in:
4.9 ours vs 5.2 theirs (same file: none 4.55 + 0.34; 5.16 + 0.04). Upstream has its own
team-pressure trigger switched off: `teamAIcontroller.cpp` line 223, comment "DISABLED, interferes
with other defense AI code for now" (calls `ApplyTeamPressure`, line 1266). Not tested by anyone.

**Tight marking** (`set_marking(side, player, opponent)`, v4 check
`manager/situation_marking4.py`). Board `marking` (`runs/situations/marking_tight_v4/summary.md`,
40 matches): marker 7.58 ± 0.33 m closer after 3 s 🟢, within 3 m of his man +0.72 ± 0.02 🟢.
**xG never measured.** Question: does centre-back A (slot 2) tight on their striker (their slot 9)
cut their xG, or open space behind him?

**Your offset** (`origin/lever-offset` 7f06df1): deep striker PASS (−13.09 ± 0.74 m); full-back 15 m
up reached +9.49 ± 0.56. Cause found on Tejas's machine: every off-ball player is held just onside
of their last defender (`elizacontroller.cpp` line 867, `forceNoOffside`); the offset is added after
the formation bounds, so those are not the cap. Not a bug: a target behind their back line is
offside. Next: xG test of the profiles that pass. **Your sweeper** (`origin/duty-sweeper` 04962fe):
the keeper's movement command is pushed last in his queue (`elizacontroller.cpp`, the `else { //
keeper?` branch at the end of `RequestCommand`), after deflect / ball-control / trap commands;
your STATUS.md hypothesis. Next: the tick trace you proposed.

## 2. What to build

1. **Breakdown first** for counter and press: the scripts exist (`ops/diag/counter_diag2/diag.py`,
   `ops/diag/press_diag2/diag.py`; copy into your branch, they register a SITUATION and measure each
   link). For marking, write one: their striker's shots / xG in 10 s, where he receives, and how
   far centre-back A is from the back line when he does.
2. **Hypothesis list** before building: for each lever, 2-4 causes for the break point, each with
   the observation that would tell it apart. Write it into `docs/levers/<lever>.md` before any run.
3. **Engine fixes**, each its own setter or option: off by default; inert check against a reference
   trace from your unpatched build (`python -m manager.marking_check --inert-trace out.npz`, then
   `--compare ref.npz out.npz` must print `INERT: identical`).
4. **Screen** all fixes as arms on spare seeds (not counted), pick the one that moves the broken link
   AND leans xG the right way.
5. **Pre-register** (`runs/<name>/PREREGISTERED.md`, dated, `frozen.sha256` over it and the script,
   committed) before counted matches. Whole matches as `manager/slotfix_matches.py` (compact,
   keeper v3, game AI 0.95 v 0.95, 128 paired seeds, every arm on every seed).

**Seeds: 12001-12999 only** (Tejas's machine uses 10101-11020 and 10541-10620). Outputs in `runs/`
(git-ignored); commit only `summary.md`, `matches.jsonl` / `situations.jsonl`, `PREREGISTERED.md`,
`frozen.sha256` with `git add -f`.

## 3. Rules against made-up results (Tejas checks every one)

1. **Every number names its file and n.** If you did not read it in this session, do not write it.
   Say "not measured" instead of estimating.
2. **Check every name before writing it**: `grep` the function, `ls` the file, on the branch you
   mean (`git show <branch>:<path>`). Engine code differs between branches.
3. **Start every report with "Assumptions:"**, a list of what you took as true without checking.
4. **Label guesses**: "hypothesis" for a cause not yet measured; "proposal (Tejas's call)" for a
   threshold nobody agreed. A cause is "found" only with a measurement or a quoted code line.
5. **Never "no effect" / "inconclusive"**: say which link did not move, by how much (± SE, n), and
   the leading hypotheses with what would separate them.
6. **If your recomputation disagrees with this brief, the recomputation wins**: say so and fix it.
   (This happened: three press / counter figures in an earlier hand-over were wrong.)

## 4. Oversights to look for (what has actually gone wrong here)

1. **Wrong slots** (happened: counter v1-v3, offset v2 used label slots). Print slot names next to
   every slot you pass.
2. **Stale engine** (happened). Each run: `PYTHONPATH=<shim>:upstream:.`; pin a copy of
   `libgame.dylib` per version. After a build, check the log shows your `.cpp` recompiled and the
   library time changed (a 5-second "build" here was real only because make recompiled 2 files;
   check, do not assume). `ops/build_engine.sh` has Tejas's path in `E=`: change it to yours.
3. **Header changes rebuild most of the engine**: expect minutes, not seconds.
4. **Trigger that never fires**: "seed ?: 0 situations" is not a crash, but the summary step then
   crashes on an empty list (happened). Smoke-test on a seed that has moments.
5. **numpy ints in results**: `int64 is not JSON serializable` (happened twice). Cast with `int()`.
6. **Kick-off contamination** (happened): exclude moments within 6 s of the ball at the centre spot.
7. **SE over the wrong unit**: mean ± SE over matches (seeds), never over moments or steps.
8. **Pass mark moved after results**: `shasum -a 256 -c frozen.sha256` before and after.
9. **Difficulty**: set both `left_team_difficulty` and `right_team_difficulty` (0.95).
10. **A screen with fewer than ~20 moments per arm cannot pick anything**: widen seeds, do not read
    tea leaves.
11. **Commits**: no Co-Authored-By / "Generated with" lines. Do not edit `docs/DECISIONS.md` or other
    people's branches. `nice -n 19` on every run.

## 5. Pass marks (proposals, Tejas's call; write the final ones down before running)

- Counter: xG for vs no counter higher by > 2 SE AND xG against not higher by > 2 SE (128 matches).
- Press: xG against vs no press lower by > 2 SE AND xG for not lower by > 2 SE; no-harm: ours
  goal-side of the ball not lower by > 2 SE.
- Marking: their xG vs no order lower by > 2 SE AND our xG for not lower by > 2 SE.
- Control that should fail: the base arm against itself on a second seed set, within 2 SE.

## 6. How to report

`docs/levers/<lever>.md` on your branch: Assumptions; verdict (xG, ± SE, n); lever board output;
break point with cause and code line; fixes tried; what is next. Push your branch and tell Tejas.

## 7. Afterwards

Levers that pass become parts of playstyles that must beat each other in a rock-paper-scissors cycle
(one safe style that beats everything is a failure). A lever with a specific edge (beats one kind of
opponent) is worth more than an all-rounder. Keep setter names and arguments stable once it passes.
