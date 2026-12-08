# Which duty leaks shots: pre-registration (2026-12-08 03:55, before any match)

Why: the freeze re-check (runs/duty_freeze) found, with pressing and stepping out both on, shots
against +0.47 ± 0.16 and xG against +0.15 ± 0.06 per match (64 pairs). Which duty causes it?

Setup: `manager/duty_split_check.py`, engine shim engine_slide (same as runs/duty_freeze). Compact
all match, keeper v3, AI 0.95 v 0.95, opponent style from the seed, full time, stall breaker off.
Arms: off, press (set_press(3, 50 m, 10 m)), step (set_step_out(12 m), slots 4 and 5), both.
Seeds 5201-5328 (128), every arm on every seed. off and both on 5201-5264 are reused from
runs/duty_freeze after re-playing 8 of them (4 seeds x 2 arms) and finding them identical
(score, xG, shots against, freeze); if not identical, the run stops.

Measure (paired by seed, mean ± SE over the 128 matches): shots against per match, arm - off.

Pass mark, per duty alone: it "leaks" if shots against (arm - off) is higher by more than 2 SE.
Reported with no pass mark: xG against, xG for, goal difference, goals against, freezes, both - off.

Decision: the leaking duty gets the engine fix first (press -> the players behind cover the gap the
chasers leave; step out -> the other centre-back and the full-back cover the space behind the one who
steps). Neither leaks alone but both does -> the two together leave the centre empty: cover rule for
the combination. Nothing leaks on 128 -> the 64-pair result was luck; no fix.

Fix 2026-12-08 04:00 (no match counted yet): the first start stopped at the reuse check because it
compared the fresh result's tuples with the stored lists ((0, 0) != [0, 0]); seed 5201 off was in
fact identical. The check now compares the stored (JSON) form. Pass mark and measures unchanged.

Change 2026-12-08 04:05 (no match counted yet): the reuse check then found seed 5240 (off) not
identical to the freeze run (same score, shots and xG against, but xG for 0.00 vs 1.54), so whole
matches do not replay exactly and nothing is reused: all 4 arms are played on all 128 seeds (512
matches). Pass mark and measures unchanged.

Re-run 2026-12-08 04:25: the first full run (moved to invalid_stacked/) is invalid: the duty
wrapper stacked across matches in one worker, so nearly every match had both duties ("both - off"
came out exactly 0.000 on shots, xG and goals against). Fixed: the original tactics function is
wrapped once per process. Same seeds, arms, measure and pass mark.
