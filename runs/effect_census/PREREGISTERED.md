# Effect census: pre-registration (2026-12-08, before any counted match)

Why: press (cover, no slide), marking and mindset on attackers each passed their own narrow test
(runs/press_noslide, runs/situations/marking_tight_v3, runs/situations/mindset_att), but none says
how much the lever changes a whole match. The manager should only be offered levers that do.

Method: `manager/effect_census.py`. Whole matches as manager/press_noslide_check.py (compact, keeper
v3, AI 0.95 v 0.95, opponent style from the seed, full time, stall breaker off), engine shim
engine_census (= lib_counter3, inert check passed; counter runs off). Seeds 9001-9128 (new), every
arm played on every seed. Arms, each lever alone, set as in its passed test: off; press
(set_press(3, 50 m, 10 m) + set_press_cover(0.3) + set_press_slide(False)); marking (our left CB,
slot 4, marks their CF, slot 2); mindset (1.0 on slots 1, 7, 8, 9, 10).
Smoke (seed 6020, not counted): all four arms ran and differ.

Measures (arm - off, paired by seed, mean ± SE over the 128 matches): goal difference (headline),
goals for, goals against, xG for, xG against, shots against; freezes per arm.

This is a measurement, not a pass/fail test. Fixed now: a lever "changes the match" if goal
difference OR xG for OR xG against moves by more than 2 SE; "hurts" if goal difference falls by
more than 2 SE or shots against rise by more than 2 SE. A lever that changes nothing is reported
as decoration for the manager; one that hurts alone is flagged before it goes into styles.
