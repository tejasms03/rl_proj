# Counter runs v3 (into the gap, after 1 s held), situation check: pre-registration (2026-12-08, before any counted replay)

Why v3: v2 (runs/situations/counter_v2, 40 matches, 300 situations) FAILED: final_third_15s
-0.051 ± 0.042, though runners moved (+5.1 ± 0.4 m at 4 s) and the offside problem was gone.
Diagnosis (21 situations, seeds 7081-7083, not counted): an open lane from carrier to a runner
existed in only 5% of carrier time with v2 runs (7% without); 6 of 21 trigger moments were lost
again within 1 s. When a lane was open the carrier mostly used it, so the runs, not the pass
choice, are the problem.

Engine change (build lib_counter3, inert check passed): (1) runs start only after the ball has been
held 1 s, then last window_s; (2) each runner aims at the middle of the widest gap in their back
line (outfield players within 12 m of their last defender, touchlines 5 m in as edges), preferring
gaps near his own y; (3) he waits 2 m onside (v2: 0.7 m) until the ball is loose and travelling
forward faster than 5 m/s, then sprints 4 m beyond the last defender. Smoke 1 (seeds 6006-6008,
0.7 m): 3 of 4 counter-arm free kicks were offside against us -> (3). Smoke 2 (seeds 6009-6012,
2 m, 26 situations): free kicks counter 0, none 2.

Method: `manager/situation_counter3.py` (v1 trigger and arms: slots 1, 2, 10, window 4 s), 15 s
per replay, new seeds 7101-7140 (40 matches), engine shim engine_counter3, all game AI, both 0.95,
compact. Situations where the ball is not held the first 1 s are left out of every measure (the
first 1 s is identical in both arms, so this filter cannot favour either arm).

Primary (counter - none, per situation, averaged per match, mean ± SE over matches):
final_third_15s = we have the ball in their final third (raw x > 1/3) within 15 s.
Pass mark: final_third_15s higher by more than 2.5 SE AND free_kick not higher by more than 2 SE.
Control (the duty ran): x_gain_4s_m higher by more than 2.5 SE, else the primary is not judged.
Mechanism (reported, no pass mark): open_lane_8s (share of carrier time with an open lane to a
runner, >5 m ahead, <40 m, no opponent within 2.5 m of the line).
Reported with no pass mark: xg_15s, shots_15s, xg_against_15s, lost_15s, in_behind_4s.
The tool's printed verdict covers the primary only; the verdict is the one above.

Decision: PASS -> whole-match check (128 seeds, paired), then into styles. FAIL with open_lane_8s
up -> lanes open but not used: carrier pass choice (set_counter_pass). FAIL with open_lane_8s not
up -> gap-running does not open lanes in this engine; counter runs shelved as a lever, reported as
a clear negative.
