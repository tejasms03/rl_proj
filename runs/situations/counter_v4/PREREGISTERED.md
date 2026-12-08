# Counter runs v4 (right players): pre-registration (2026-12-08, before any counted replay)

Why v4: v1-v3 picked runners by role label: slots 1 and 2 are a full-back and a centre-back
(manager/slots.py), so two of the three "runners" were defenders. v3 (runs/situations/counter_v3)
FAILED: final_third_15s -0.022 ± 0.038; runners moved (+3.7 ± 0.3 m). Shelved on that basis; this
re-tests it on the real front three.

Method: `manager/situation_counter4.py` = v3 (engine logic: 1 s held, run into the widest gap,
wait 2 m onside; trigger, measures, 15 s) with runners 8, 9, 10 (the front three). New seeds
10101-10140 (40 matches), engine lib_slotfix (contains the v3 counter logic; inert check passed),
all game AI, both 0.95, compact. Smoke (seed 6051, not counted) before this file.

Pass mark (as v3): final_third_15s higher by more than 2.5 SE AND free_kick not higher by more
than 2 SE. Control: x_gain_4s_m higher by more than 2.5 SE (else not judged). open_lane_8s and the
rest reported with no pass mark. The tool's printed header is not the verdict.

Decision: PASS -> whole-match check, then into styles. FAIL -> counter runs stay shelved.
