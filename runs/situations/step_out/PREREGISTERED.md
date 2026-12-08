# Situation replay, stepping out (engine fix): pre-registration (2026-12-08, before any replay)

Why: a defender never steps straight forward to engage (NeedDefendingMovement), and a close
defender never challenges, because the engine stops defending once our side is "best
possession" (closer to the ball), even while their player has it. Engine change (Tejas's logic,
`set_step_out(side, player, range_m)`): if their carrier is in front of this player and within
range, he engages him straight; as a duty player he challenges whenever their player has the
ball, and commits to a sliding tackle when the ball is 0.6-1.8 m away. Debug on 4 snapshots: he
now slides and knocked the ball loose where before the carrier kept it 2.4 s. None set = upstream
(inert check required first).

Method: `manager/situation_press.py step_out` (situation_replay tool), seeds 5091-5150 (60
matches, new), every player game AI, both 0.95, our side compact. Snapshot each time their
carrier has held the ball 0.5 s in open play 15-35 m from our goal, in front of one of our
centre-backs (slots 4, 5) and within 15 m of him (>= 5 s apart, <= 12 per match); replay 10 s
with the whole team: none vs both CBs set_step_out(12 m).

Primary (step_out - none, per situation, averaged per match, mean ± SE over matches):
- cb_closest_3s_m: closest CB-carrier distance within 3 s (m).
- won_10s: we win the ball within 10 s (0/1).

Pass mark: either primary moves by more than 2.5 SE. Reported with no pass mark:
steps_until_challenged, where won, danger_10s (ball in our box area within 10 s: the cost).

Decision: PASS -> stepping out is a working duty; then re-check freezes with it on. FAIL -> trace,
fix, re-test.
