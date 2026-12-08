# Situation replay, centre-back duty (panic-clearance fix): pre-registration (2026-12-08, before any replay)

Why: the CB mindset replay (runs/situations/cb_mindset) failed because the engine's panic
clearance, the thing mindset 0.5 switches off, only acts within 16 m of the player's goal.
Engine change (Tejas's call): a player given a mindset from Python panic-clears over his whole
defensive third (35 m); below 0.25 only, as before. No mindset set = upstream (inert check
required before any replay).

Method: `manager/situation_cb_duty.py` (situation_replay tool, unchanged measures), seeds
4831-4890 (60 matches, new), every player game AI, both 0.95, our side compact. Snapshot each
time one of our centre-backs (slots 4, 5) gets the ball in open play (>= 5 s apart, <= 12 per
match); replay 10 s with the whole team, three arms: as given, both CBs stoppers (duty 0),
both ball-players (duty 0.5). Exact replay, arms paired per situation.

Primary (ball_player - stopper, per situation, averaged per match, mean ± SE over matches):
- given_away: his release goes to them or out of play before one of ours gets it (0/1).
- kept_10s: the ball is ours 10 s after he got it (0/1).

Pass mark: either primary moves (either direction) by more than 2.5 SE. Given vs the two duties,
gain_m, completed, held_steps, ball_dx_m reported with no pass mark.

Decision: PASS -> the duty changes what a centre-back does with the ball; stopper and
ball-player are usable roles for styles. FAIL -> the clearance rule is not what limits it; look
at the pass choice itself.
