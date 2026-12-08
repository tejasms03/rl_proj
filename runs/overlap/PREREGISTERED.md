# Overlapping full-back, whole matches: pre-registration (2026-12-08, before any counted match)

**Why.** The situation check passed (runs/situations/overlap: full-back forward gain +4.0 ± 0.7 m
in 3 s). The space the full-back leaves behind could cost us in whole matches.

**Setup.** `manager/overlap_check.py`, as `manager/press_noslide_check.py`: `ai_env.play_fixed`,
our style compact all match, keeper v3, game AI 0.95 v 0.95, opponent style from the seed, full
time, stall breaker off; engine `ops/local/engine_overlap` (commit 3199905 build, inert-checked).
Arms: off, overlap (`set_overlap` LB 3 with LM 10 and RB 6 with RM 1, re-set at each manager
decision; the original `_apply` is wrapped once per process). Seeds 7401-7528 (128), every arm
played (whole matches do not replay exactly). Paired by seed, mean ± SE over matches.

**Pass mark.** Shots against, overlap − off: **not higher by more than 2 SE** → PASS.
Reported, no pass mark: xG against, xG for, goal difference, goals against, freezes. Leak check:
overlap must differ from off on xG in most of the 128 seeds.

**Decision.** PASS → the overlap goes into styles. FAIL → it costs shots against; report, and
the style work decides whether to use it only in some styles.
