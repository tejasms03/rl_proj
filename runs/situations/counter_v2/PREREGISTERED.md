# Counter runs v2 (stay onside), situation check: pre-registration (2026-12-08, before any counted replay)

Why v2: v1 (runs/situations/counter, 39 matches) FAILED: runners moved (+6.3 ± 0.5 m at 4 s, control
passed) but our xG in 10 s did not (+0.001 ± 0.004), and free kicks rose +7.5 ± 1.9 points.
Engine offside log (GRF_LOG_OFFSIDE) on all 43 free-kick replays: 21 of 32 with counter runs were
offside against us, 2 of 11 without. Also, 10 s xG after winning the ball in our half is tiny
(0.011), too weak a measure.

Engine change (build lib_counter2, inert check passed): a counter runner waits 0.7 m onside of
their last outfield defender (or of the ball if further forward) until the ball is loose and
travelling forward faster than 5 m/s, then sprints 4 m beyond the last defender.
Smoke (seeds 6003-6005, 19 situations, not counted): runners +5.1 m at 4 s.

Method: `manager/situation_counter2.py` (v1 trigger and arms: slots 1, 2, 10, window 4 s), 15 s per
replay, new seeds 7041-7080 (40 matches), engine shim engine_counter2, all game AI, both 0.95,
compact.

Primary (counter - none, per situation, averaged per match, mean ± SE over matches):
final_third_15s = we have the ball in their final third (raw x > 1/3) within 15 s.
Pass mark: final_third_15s higher by more than 2.5 SE.
Control: x_gain_4s_m higher by more than 2.5 SE (else the duty did not run; primary not judged).
Reported with no pass mark: free_kick (must not rise as in v1), xg_15s, shots_15s, xg_against_15s,
lost_15s, in_behind_4s.

Decision: PASS -> whole-match check, then into styles. FAIL with the control passing and free kicks
back near the none arm -> runs no longer offside but not used: the carrier does not play the ball
to them; look at the pass choice (a forward pass toward a runner), fix, re-test.
