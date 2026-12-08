# Press without the chaser slide: pre-registration (2026-12-08 11:05, before any match)

Why: press with cover still costs us: runs/stepcover (128 seeds) shots against +0.31 ± 0.11, xG
for -0.27 ± 0.06, goal difference -0.40 ± 0.11 vs no duties. Diagnosis (runs/press_diag,
runs/situations/press_trace, press_trace2): not stamina (+0.035 tired), not dribbles or long
balls; 26% of press moments end in a restart (4% without), all free kicks, 17 of 28 to them, in
midfield. Suspect: the committed sliding tackle given to duty players (build lib_slide).

Engine change (Tejas's logic, `set_press_slide(side, on)`, build lib_noslide, inert check passed):
on=False -> the press chaser never commits to a slide (standing tackle only); a defender stepping
out still may. Default on (as before).

Setup: `manager/press_noslide_check.py` (as manager/press_cover_check.py), engine shim
engine_noslide. Compact all match, keeper v3, AI 0.95 v 0.95, opponent style from the seed, full
time, stall breaker off. Arms: off; cover (set_press(3, 50 m, 10 m) + set_press_cover(0.3));
noslide (cover + set_press_slide(False)); noslide_step (noslide + set_step_out(12 m), slots 4, 5).
New seeds 5901-6028 (128), every arm played (512 matches).

Pass mark (both), paired by seed, mean ± SE over the 128 matches (is the press now safe?):
(1) xG for, noslide - off, not lower by more than 2 SE;
(2) shots against, noslide - off, not higher by more than 2 SE.
Reported with no pass mark: xG against, goal difference, goals against, freezes, every arm - off,
and noslide - cover.

Decision: PASS -> the press (cover, no slide) goes into styles; noslide_step says whether with
stepping out. FAIL -> if free kicks are gone (replay check runs/situations/press_noslide) but xG
for still drops, trace our possessions after a press win; if free kicks remain, find which tackle
still fouls; fix, re-test.
