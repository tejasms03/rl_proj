# Lever bars: how to read them, when a lever is ready, and the method (2026-12-08)

> **⏸ ON HOLD (2026-12-08 night): do not start anything in this hand-off.** It is not the latest
> version. Tejas is finishing the low block (counter from deep regains, tight marking) on his machine
> right now; your updated job comes after that, in a new version of this zip. Until then: no
> builds, no runs, no branches from this.


Every line below is printed by `python ops/diag/lever_board.py <name>` from the result file named
under it (specs: `docs/levers/board.json`). Nothing is typed by hand. Re-run it after every run and
paste its output into your report.

## The rule (Tejas, 2026-12-08): fix the styles; a lever only as far as a style needs it

The demo opponent is one human controlling one player; his team keeps the default shape. Our
manager picks **gegenpress** (beats a human who keeps the ball) or **low block + counter** (beats a
human who goes long, counters, crosses). So the xG pass mark belongs to the **style**, tested
against the human habit it should beat. A lever's job is narrower: do its move every time, and
break nothing. That is what the bar and the ladder below measure.

## How to read a bar

- **Bar** `▓▓▓░░░`: the links of the move that work, in order, up to the first one that does not.
  "breaks at" names that link: that is where to dig next.
- **Colours**, against the wanted direction: 🟢 moved the good way by more than 2 SE; 🔴 the bad way
  by more than 2 SE; ↗🟢? / ↘🔴? leaning (0.5 to 2 SE); ⚪ flat (under 0.5 SE) or not measured.
- **No-harm line**: things a fix must not make worse. Any 🔴 there blocks the lever. Not measured
  also blocks it: an unmeasured harm is not "no harm".
- **replay xG**: diagnosis. It may be flat; it must not be 🔴.
- **READINESS**: the level reached on the ladder below and what the next level needs.

## When is a lever ready? (L3; the ladder is computed by the board, not typed)

| level | name | what has to be true | measured how |
|---|---|---|---|
| L0 | built | setter exists, off by default, `INERT: identical` (spec `"inert"`) | `manager.marking_check --inert-trace` / `--compare` |
| L1 | moves | link 1 (the player does what he is told) 🟢 by > 2 SE | situation replay, spare seeds |
| L2 | chain | every link before xG 🟢 AND guards measured, none 🔴 AND replay xG not 🔴 | situation replay, spare seeds (screen) |
| L3 | **LEVER READY** | L2 again on a pre-registered run: 40 seeds, pass mark written and frozen before it; spec `"frozen"` names the `frozen.sha256`, and the board re-checks the hashes | situation replay, counted seeds |

At L3 the lever goes into its style. The style test (Tejas's machine) decides: does the style play
its way, and does it beat its human habit on xG by > 2 SE. If it does not, the diagnosis names the
weak lever and it comes back with the measured reason. Screens can climb L1-L2 as often as needed;
L3 is one counted run per version, and a version that changes after the freeze starts again at L2.

## The method that moves a bar (worked example: the overlap, round by round)

Each round: (1) read the bar, take the first link that is not 🟢; (2) measure what happens at that
link on replayed moments (positions, numbers, who has the ball, what the engine decides);
(3) name the cause: space, numbers, timing or an engine rule, with the code line; (4) build 2-3 fixes
as options (off by default, inert-checked); (5) screen them on spare seeds; (6) re-print the bar.

**Round 0 → 1-2.** Broke at "full-back gets ahead of the ball". Measured
(`ops/diag/evidence/overlap_diag_summary.md`, 29 moments, 13 matches, overlap arm): the full-back
ran (+4.3 ± 1.1 m in 3 s) but the winger never passed to him (0 of 29); the winger kept the ball
3.9 s on average and lost it in 37% of moments; the full-back was ahead, free and with a clear lane
while the winger still had it in only +3% ± 3% of moments, and got there late in +13% ± 8%. Cause:
timing (the run waited for a 0.5 s hold, so he arrived after the winger had decided) and the
engine's pass choice (no reason to pick him). Fixes: early run, pass bonus 0.1, winger waits 1.5 s
(screen: `ops/diag/evidence/overlap_screen_summary.md`). Result: the bar went 17% → 50%; ball
reaches the full-back 5% → 32% of moments (`overlap_after_summary.md`).

**Round 1-2 → 3a.** Broke at "ball goes into the box". Measured (40 receptions): he receives 37 m
from the byline with 0.07 of ours in the box; 1 cross in 40. Cause: numbers (nobody in the box) and
an engine rule (one attacking runner at a time, `SelectAttackingRunPlayer`). Fix v1 (run into the
box) stalled 14 m short: the offside rule held him at their last line. Fix v2 (hold onside, sprint
when the full-back releases it): striker in the box 3 s later 4% → 35% (+0.40 ± 0.12 🟢).

**Round 3a → 3b.** Still broke at "ball goes into the box". An engine print of every pass decision
(1,071 candidates) showed the cross rated 0.002 whatever the flat penalty: upstream counts every
defender near the landing spot plus 2.5 s (`elizacontroller.cpp` `_GetPassingOdds`). Fix: in the
landing half, a defender counts only if he is nearer the landing spot than our man. Result: high
balls chosen 4 of 907 → 61 of 584 decisions; crosses vs the round-2 fix +0.050 ± 0.027.

**Where it stands:** L1 (of 3). The cross link is ↗🟢? (+0.044 ± 0.036 vs no overlap), xG still ↘🔴?
(−0.019 ± 0.013): the overlap takes the ball from a winger who used to shoot. Next round: the
winger-or-full-back decision.

### The overlap, round by round (Tejas's lever; shows the method, not your work)

#### Overlap ROUND 0: Aniketh's overlap as built, vs no overlap (screen, spare seeds 10516-10540)  
replay xG, diagnosis (xG for, want ↑): ↘🔴? -0.004 ± 0.005 over 23 matches  
`▓▓░░░░░░░░` 17% of the move works · 83% left · breaks at: full-back gets ahead of the ball  
READINESS: L1 of 3 `▓░░` · next (L2): every link before xG 🟢 (first one not: full-back gets ahead of the ball)  
  1. 🟢 full-back runs forward (3 s, m) (want ↑): +4.335 ± 0.681  [base 3.177, 23 matches]  
  2. ↗🟢? full-back gets ahead of the ball (want ↑): +0.043 ± 0.056  [base 0.120, 23 matches]  
  3. ↗🟢? ball reaches the full-back (want ↑): +0.029 ± 0.056  [base 0.048, 23 matches]  
  4. ↘🔴? ball goes into the box (cross) (want ↑): -0.014 ± 0.010  [base 0.048, 23 matches]  
  5. ⚪ we get shots (want ↑): -0.003 ± 0.019  [base 0.133, 23 matches]  
  6. ↘🔴? xG goes up (the point of it) (want ↑): -0.004 ± 0.005  [base 0.045, 23 matches]  
↘🔴? no-harm check: nothing worse by > 2 SE, but leaning worse: free kicks (whistle stops play) +0.016 ± 0.012  (⚪ xG against in 10 s +0.000 ± 0.000 · ↗🟢? we lose the ball in 10 s -0.045 ± 0.064 · ↘🔴? free kicks (whistle stops play) +0.016 ± 0.012)  
  source: ops/diag/evidence/overlap_screen_summary.md  

#### Overlap ROUND 1-2: + early run, pass nudge, winger waits, vs no overlap  
replay xG, diagnosis (xG for, want ↑): ↘🔴? -0.031 ± 0.018 over 39 matches  
`▓▓▓▓▓░░░░░` 50% of the move works · 50% left · breaks at: ball goes into the box (cross)  
READINESS: L1 of 3 `▓░░` · next (L2): every link before xG 🟢 (first one not: ball goes into the box (cross))  
  1. 🟢 full-back runs forward (3 s, m) (want ↑): +6.357 ± 0.590  [base 3.041, 39 matches]  
  2. 🟢 full-back gets ahead of the ball (want ↑): +0.263 ± 0.064  [base 0.144, 39 matches]  
  3. 🟢 ball reaches the full-back (want ↑): +0.270 ± 0.046  [base 0.054, 39 matches]  
  4. ⚪ ball goes into the box (cross) (want ↑): +0.002 ± 0.021  [base 0.027, 39 matches]  
  5. ↘🔴? we get shots (want ↑): -0.090 ± 0.057  [base 0.243, 39 matches]  
  6. ↘🔴? xG goes up (the point of it) (want ↑): -0.031 ± 0.018  [base 0.088, 39 matches]  
↘🔴? no-harm check: nothing worse by > 2 SE, but leaning worse: we lose the ball in 10 s +0.052 ± 0.032; free kicks (whistle stops play) +0.017 ± 0.012  (⚪ xG against in 10 s +0.000 ± 0.000 · ↘🔴? we lose the ball in 10 s +0.052 ± 0.032 · ↘🔴? free kicks (whistle stops play) +0.017 ± 0.012)  
  source: ops/diag/evidence/overlap_after_summary.md  

#### Overlap ROUND 3a: + striker runs on the cross, vs no overlap (spare seeds 10581-10620)  
replay xG, diagnosis (xG for, want ↑): ↘🔴? -0.022 ± 0.012 over 35 matches  
`▓▓▓▓▓▓░░░░` 57% of the move works · 43% left · breaks at: ball goes into the box (cross)  
READINESS: L1 of 3 `▓░░` · next (L2): every link before xG 🟢 (first one not: ball goes into the box (cross))  
  1. 🟢 full-back runs forward (3 s, m) (want ↑): +6.563 ± 0.641  [base 3.126, 35 matches]  
  2. 🟢 full-back gets ahead of the ball (want ↑): +0.173 ± 0.064  [base 0.162, 35 matches]  
  3. 🟢 ball reaches the full-back (want ↑): +0.192 ± 0.054  [base 0.048, 35 matches]  
  4. 🟢 striker in the box 3 s after full-back gets it (want ↑): +0.400 ± 0.121  [base 0.043, 15 matches, vs fix]  
  5. ⚪ ball goes into the box (cross) (want ↑): +0.008 ± 0.027  [base 0.048, 35 matches]  
  6. ↘🔴? we get shots (want ↑): -0.072 ± 0.036  [base 0.181, 35 matches]  
  7. ↘🔴? xG goes up (the point of it) (want ↑): -0.022 ± 0.012  [base 0.062, 35 matches]  
↘🔴? no-harm check: nothing worse by > 2 SE, but leaning worse: xG against in 10 s +0.002 ± 0.002; whistle stops play +0.051 ± 0.036  (↘🔴? xG against in 10 s +0.002 ± 0.002 · ⚪ we lose the ball in 10 s -0.001 ± 0.051 · ↘🔴? whistle stops play +0.051 ± 0.036)  
  source: ops/diag/evidence/overlap_fin2_situations.jsonl  

#### Overlap ROUND 3b: + run on the cross + cross judged by the race to the landing spot, vs no overlap (spare seeds 10581-10620)  
replay xG, diagnosis (xG for, want ↑): ↘🔴? -0.019 ± 0.013 over 35 matches  
`▓▓▓▓▓░░░░░` 50% of the move works · 50% left · breaks at: ball goes into the box (cross)  
READINESS: L1 of 3 `▓░░` · next (L2): every link before xG 🟢 (first one not: ball goes into the box (cross))  
  1. 🟢 full-back runs forward (3 s, m) (want ↑): +6.563 ± 0.641  [base 3.126, 35 matches]  
  2. 🟢 full-back gets ahead of the ball (want ↑): +0.173 ± 0.064  [base 0.162, 35 matches]  
  3. 🟢 ball reaches the full-back (want ↑): +0.183 ± 0.054  [base 0.048, 35 matches]  
  4. ↗🟢? ball goes into the box (cross) (want ↑): +0.044 ± 0.036  [base 0.048, 35 matches]  
  5. ↘🔴? we get shots (want ↑): -0.057 ± 0.040  [base 0.181, 35 matches]  
  6. ↘🔴? xG goes up (the point of it) (want ↑): -0.019 ± 0.013  [base 0.062, 35 matches]  
↘🔴? no-harm check: nothing worse by > 2 SE, but leaning worse: xG against in 10 s +0.002 ± 0.002; whistle stops play +0.041 ± 0.035  (↘🔴? xG against in 10 s +0.002 ± 0.002 · ⚪ we lose the ball in 10 s +0.013 ± 0.057 · ↘🔴? whistle stops play +0.041 ± 0.035)  
  source: ops/diag/evidence/overlap_race_situations.jsonl  

### Your three levers now (start here)

#### Counter-attack runs v4 (front three 8, 9, 10), vs no counter  
replay xG, diagnosis (xG for in 15 s, want ↑): ⚪ -0.001 ± 0.008 over 38 matches  
`▓▓▓░░░░░░░` 33% of the move works · 67% left · breaks at: open lane to a runner  
READINESS: L1 of 3 `▓░░` · next (L2): every link before xG 🟢 (first one not: open lane to a runner)  
  1. 🟢 runners go forward in 4 s (m) (want ↑): +3.289 ± 0.227  [base 2.830, 38 matches]  
  2. 🟢 a runner gets in behind (want ↑): +0.048 ± 0.017  [base 0.025, 38 matches]  
  3. ↗🟢? open lane to a runner (want ↑): +0.012 ± 0.013  [base 0.150, 38 matches]  
  4. ↘🔴? we reach their final third (want ↑): -0.021 ± 0.036  [base 0.381, 38 matches]  
  5. ⚪ we get shots (want ↑): +0.002 ± 0.020  [base 0.063, 38 matches]  
  6. ⚪ xG goes up (want ↑): -0.001 ± 0.008  [base 0.023, 38 matches]  
↘🔴? no-harm check: nothing worse by > 2 SE, but leaning worse: xG against in 15 s +0.007 ± 0.007; whistle stops play +0.014 ± 0.018  (↘🔴? xG against in 15 s +0.007 ± 0.007 · ⚪ we lose the ball +0.008 ± 0.050 · ↘🔴? whistle stops play +0.014 ± 0.018)  
  source: runs/situations/counter_v4/summary.md  

#### Press (3 hunters, 50 m line, push 10 m, cover 0.3, no slides), vs no press  
replay xG, diagnosis (xG against in 15 s, want ↓): ⚪ -0.005 ± 0.011 over 15 matches  
`▓▓░░░░░░░░` 20% of the move works · 80% left · breaks at: we win it back in 10 s  
READINESS: L1 of 3 `▓░░` · next (L2): every link before xG 🟢 (first one not: we win it back in 10 s)  
  1. 🟢 more of ours within 8 m of the ball (want ↑): +0.231 ± 0.099  [base 2.133, 15 matches]  
  2. ⚪ we win it back in 10 s (want ↑): +0.019 ± 0.051  [base 0.762, 15 matches]  
  3. ⚪ we keep it 3 s after winning (want ↑): -0.007 ± 0.061  [base 0.607, 15 matches]  
  4. ↗🟢? shots after winning it (want ↑): +0.012 ± 0.014  [base 0.031, 15 matches]  
  5. ⚪ xG after winning it (want ↑): +0.002 ± 0.005  [base 0.012, 15 matches]  
🔴 NO-HARM CHECK FAILS: worse by > 2 SE: ours goal-side of the ball -0.431 ± 0.111  (↗🟢? they get past the press -0.041 ± 0.036 · ↗🟢? shots against in 15 s -0.030 ± 0.029 · 🔴 ours goal-side of the ball -0.431 ± 0.111)  
  source: ops/diag/evidence/press_diag_summary.md  

#### Tight marking v4 (named defender on a named attacker), vs no order  
replay xG: ⚪ NOT MEASURED in this test (replay measured distance only; whole-match test on CB A vs their striker not run)  
`▓▓▓▓▓▓▓▓▓▓` 100% of the move works · 0% left · whole move works  
READINESS: L1 of 3 `▓░░` · next (L2): chain works, but no no-harm check was measured: add guards and measure them  
  1. 🟢 marker closer to his man after 3 s (m) (want ↓): -7.576 ± 0.333  [base 10.127, 40 matches]  
  2. 🟢 marker within 3 m of his man (want ↑): +0.718 ± 0.024  [base 0.050, 40 matches]  
⚪ no-harm check: NOT MEASURED in this test  
  source: runs/situations/marking_tight_v4/summary.md  
