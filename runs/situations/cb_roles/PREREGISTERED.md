# Situation replay, centre-back on-ball roles: pre-registration (2026-12-08, before any replay)

Why: mindset did not separate a ball-playing CB from a stopper (runs/situations/cb_duty FAIL); a
command log showed both execute the same passes (the panic clearance almost never decides).
Engine change (Tejas's logic, `set_on_ball_style`): stopper = in our half with an opponent within
6 m he clears long first; ball-player = never panic-clears, prefers the short pass when its odds
are >= 60% of the best long one. None set = upstream (inert check required first).
Smoke test (3 matches, 14 situations, not counted): stopper - ball-player long-ball first action
+0.50 ± 0.17.

Method: `manager/situation_onball.py` (situation_replay tool), seeds 5031-5090 (60 matches, new),
every player game AI, both 0.95, our side compact. Snapshot each time one of our centre-backs
(slots 4, 5) gets the ball in open play (>= 5 s apart, <= 12 per match); replay 10 s with the
whole team: as given, both stoppers, both ball-players.

Primary (stopper - ball_player, per situation, averaged per match, mean ± SE over matches):
long_ball = his first on-ball action is a long or high pass (0/1).

Pass mark: long_ball moves by more than 2.5 SE. Reported with no pass mark: short_pass,
given_away, kept_10s, gain_m, and each role vs as given.

Decision: PASS -> stopper and ball-player are working roles for styles. FAIL -> trace the
commands again, fix, re-test.
