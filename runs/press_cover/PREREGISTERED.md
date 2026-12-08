# Press cover: pre-registration (2026-12-08 05:35, before any match)

Why: runs/duty_split (128 seeds): pressing alone leaks, shots against +0.45 ± 0.12 and xG against
+0.14 ± 0.04 per match; pressing with stepping out gives goal difference -0.38 ± 0.11. Stepping
out alone does not leak. Plan written there: the leaking duty gets a cover fix.

Engine change (Tejas's logic, `set_press_cover(side, shift)`, build lib_cover, inert check passed):
while the press is on, the back line (CB, LB, RB) never chases and does not push up; the back line
and the DM shift sideways toward the carrier by `shift` of the gap. shift 0 = press as before.
Smoke test (1 match, 6 situations, not counted): back line 4.3 m deeper while pressing.

Setup: `manager/press_cover_check.py` (as manager/duty_split_check.py), engine shim engine_cover.
Compact all match, keeper v3, AI 0.95 v 0.95, opponent style from the seed, full time, stall
breaker off. Arms: off, press (set_press(3, 50 m, 10 m)), cover (press + set_press_cover(0.3)),
cover_step (cover + set_step_out(12 m) on slots 4, 5). New seeds 5401-5528 (128), every arm
played (512 matches).

Pass mark (both), paired by seed, mean ± SE over the 128 matches:
(1) shots against, cover - press, lower by more than 2 SE (the cover closes the leak);
(2) shots against, cover - off, not higher by more than 2 SE (no leak left).
Reported with no pass mark: xG against and for, goal difference, goals against, freezes, and
every arm - off (cover_step - off shows whether press + step out together is now safe).

Decision: PASS -> pressing (with cover) can go into styles; cover_step tells whether it can be
combined with stepping out. FAIL (1) -> trace where the shots come from with the cover on (which
gap is still open: behind the chasers, the wide areas, or the DM space), fix, re-test. PASS (1),
FAIL (2) -> the cover helps but is not enough: larger shift or the DM holds too; re-test.
