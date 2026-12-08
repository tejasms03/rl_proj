# Stepping out suspended during the press: pre-registration (2026-12-08 06:35, before any match)

Why: runs/press_cover (128 seeds): press with cover passed (shots against +0.13 ± 0.11 vs no
duties), but cover + stepping out leaked again (+0.40 ± 0.13): a centre-back steps forward while
the cover holds the back line back.

Engine change (Tejas's logic, build lib_stepcover, inert check passed): with the press cover on,
nobody steps out while the press is on; stepping out works as before when we are not pressing.
Without the press cover nothing changes.

Setup: `manager/stepcover_check.py` (as manager/press_cover_check.py), engine shim
engine_stepcover. Compact all match, keeper v3, AI 0.95 v 0.95, opponent style from the seed, full
time, stall breaker off. Arms: off; step (set_step_out(12 m), slots 4, 5); cover (set_press(3,
50 m, 10 m) + set_press_cover(0.3)); cover_step (cover + step). New seeds 5601-5728 (128), every
arm played (512 matches).

Pass mark (both), paired by seed, mean ± SE over the 128 matches:
(1) shots against, cover_step - off, not higher by more than 2 SE;
(2) shots against, cover_step - cover, not higher by more than 2 SE.
Reported with no pass mark: xG against and for, goal difference, goals against, freezes, every arm.

Decision: PASS -> press with cover and stepping out can be used together. FAIL -> trace where the
extra shots come from (is a centre-back still stepping out at the edge of the press line?), fix,
re-test.
