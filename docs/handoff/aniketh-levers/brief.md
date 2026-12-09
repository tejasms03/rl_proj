# Brief: get three levers ready for their playstyles (Aniketh), rewritten 2026-12-08 evening

> **Superseded (2026-12-08, late): your current job is `docs/handoff/manager-v1/`.** Nothing here is to be started.


> **⏸ ON HOLD (2026-12-08 night): do not start anything in this hand-off.** It is not the latest
> version. Tejas is finishing the low block (counter from deep regains, tight marking) on his machine
> right now; your updated job comes after that, in a new version of this zip. Until then: no
> builds, no runs, no branches from this.


## 0. The job in one paragraph

**What changed since the first version (read this first).** Tejas decided: we fix the playstyles,
and a lever only as far as a style needs it. The demo opponent is **one human controlling one
player** of the other team; his other 10 keep the engine's default shape (assumption: GRF gives the
human no tactics menu). So the opponent varies only in on-ball habits (short passing, dribbling,
long balls, counters, crosses), and our manager picks between two answers:

| our style | beats a human who mostly… | levers it needs | who builds what |
|---|---|---|---|
| **Gegenpress** | keeps the ball (short passes, dribbles) | high line (block up, length held), **press**, **counter** from high regains | all of it: Tejas (counter from HIGH regains too) |
| **Low block + counter** | goes long, counters, crosses | deep block (works), **tight marking**, **counter** from deep regains | marking, counter: you |

**Update 2026-12-08 night: the press is no longer yours.** Tejas is taking gegenpress end to end
(high line + press + counter from high regains) on his machine, to hand over whole playstyles
afterwards with it as the worked example. Do not touch the press.

Your job: bring **counter and tight marking** (the low block's levers) to **L3 (lever ready)** on the readiness
ladder (`lever_bars.md`, printed by `python ops/diag/lever_board.py <name>`):
**L0** built and inert → **L1** the player does what he is told → **L2** every link of the move
before xG works (🟢 > 2 SE), the no-harm checks are measured and none is 🔴, replay xG is not 🔴 →
**L3** the same on a pre-registered replay run (frozen pass mark). **xG is no longer the lever's
pass mark**: it is measured as diagnosis, and the xG test happens on the style (Tejas's machine),
against the human habit the style is meant to beat. A lever that cannot reach L3 is a valid result
only if it names where the move breaks and why (space, numbers, timing, or an engine rule, with the
code line). **Parked, do not work on them:** your position offset and sweeper (no style needs them
now; the sweeper comes back only if the gegenpress high line concedes balls in behind). Tejas's
machine keeps the high line, the overlap, playstyles, the human-habit opponents and training.

## 1. Background you need

**Project.** Patched Google Research Football (GRF), 11 v 11; the game's own AI runs the players. We
add per-player "levers" to the C++ engine (`upstream/third_party/gfootball_engine/`), called from
Python as `env.unwrapped.<call>("left", ...)`. A manager AI is later trained to pick, every 10 s,
which plan to use (`manager/train_ai.py`, reward = xG for − xG against per 10 s). It can only pick
between plans that really work, so a style whose levers do not do their move is worth nothing to it.

**Branch.** Start from `origin/attack-run` at or after the commit that adds this file (it has the new readiness ladder).
Work on your own branches: `lever-counter`, `lever-press`, `lever-marking`.

**Slot map (`manager/slots.py`, same for both teams).** 0 GK, 1 full-back A, 2 centre-back A,
3 centre-back B, 4 full-back B, 5 mid A, 6 holding mid, 7 mid B, 8 winger A, 9 striker, 10 winger B.
The scenario's role labels do not match these (slot 2 is labelled CF, 9 CM, 5 CB); always use slots.

**Method.** `docs/levers/METHOD.md`: write the move as a chain of links → measure each link on
replayed moments (`manager/situation_replay.py`) → the first link that does not move is the break
point → name the cause → several fixes → screen → pre-register → frozen replay run. Stop after three
fix rounds per lever.

**Lever board.** `python ops/diag/lever_board.py <name>` prints, from a result file, a progress bar
(links working in order, where it breaks), replay xG (diagnosis), the no-harm line and the READINESS level (L0-L3). Specs:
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

**Parked (no style needs them now): your offset and sweeper.** Leave `lever-offset` and
`duty-sweeper` as they are. What is known stays in `origin/lever-offset` 7f06df1 and
`origin/duty-sweeper` 04962fe.

### What each style needs from your levers (proposal, Tejas's call; check it before building)

- **Counter, two cases.** The replay trigger fires only on regains **in our own half**
  (`manager/situation_counter.py` `trigger`: `o["ball"][0] < 0.0`). That is the low-block case.
  Gegenpress wins the ball **in their half**, a case never measured. Measure and report both
  (regain x < 0 and x > 0) as separate boards; L3 is needed in both.
- **Press** serves gegenpress only. A human carrier dribbles and keeps the ball, so "won back in
  10 s" is the link that matters. The no-harm 🔴 (ours goal-side of the ball −0.43 ± 0.11) must
  clear. Tejas is building the high line here; until it lands, measure press on the current base
  and do not build a high line yourself. When it lands, re-measure press with it (Tejas will say).
- **Tight marking** serves the low block against long balls and crosses. Its chain stops at
  "marker within 3 m" today (L1: no guard measured). Extend it to: their striker receives less →
  their striker shoots less; guards: their xG in 10 s, space behind our back line, our marker
  pulled out of the line (m).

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
   without a guard 🔴 or replay xG 🔴.
5. **Pre-register** (`runs/<name>/PREREGISTERED.md`, dated, `frozen.sha256` over it and the script,
   committed) before the counted replay run: 40 spare seeds, every arm on every seed. Add
   `"frozen": "runs/<name>/frozen.sha256"` and `"inert": ...` to the lever's spec in
   `docs/levers/board.json`; the board only shows L3 if those hashes still match.
6. **Print the board after every run** and paste it into your report. No whole-match runs per
   lever: the whole-match xG test is the style's, on Tejas's machine.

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

A lever is **ready (L3)** when, on a pre-registered replay run (40 seeds, mean ± SE over matches):
- every link before xG is 🟢 (moved the wanted way by > 2 SE);
- every guard is measured and none is 🔴 (worse by > 2 SE);
- replay xG is not 🔴 (diagnosis only; it may be flat).

Per lever (the links are yours to write in `board.json` before the run; these are the minimum):
- **Counter** (twice: regains in our half, regains in their half): runners forward, in behind,
  open lane, final third, shots 🟢; guards xG against, ball lost, whistle.
- **Press**: ours within 8 m, won back in 10 s 🟢; guards ours goal-side of the ball, they get past
  the press, shots against.
- **Marking**: marker within 3 m, their striker receives less, their striker shoots less 🟢; guards
  their xG in 10 s, space behind our line, marker out of the line.
- Control that should fail: the base arm against itself on a second seed set, every link within
  2 SE.

## 6. How to report

`docs/levers/<lever>.md` on your branch: Assumptions; verdict (xG, ± SE, n); lever board output;
break point with cause and code line; fixes tried; what is next. Push your branch and tell Tejas.

## 7. Afterwards

L3 levers go into their styles on Tejas's machine. The style test: does the style play its way (its
signature, e.g. gegenpress wins the ball higher up) and does it beat the human habit it is meant to
beat on xG (> 2 SE), against opponents scripted to play that habit. If a style fails, the
diagnosis names which lever is the weak link, and that lever comes back to you with the measured
reason. Keep setter names and arguments stable once a lever is at L3.
