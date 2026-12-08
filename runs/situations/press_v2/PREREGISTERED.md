# Situation replay, team pressing (engine fix): pre-registration (2026-12-08, before any replay)

Why: pressing styles lose to compact partly because the engine cannot press: its team-pressure
trigger is disabled, at most 2 players hunt, and a defender never steps straight forward.
Engine change (Tejas's logic, `set_press(side, chasers, line_m, push_m)`): when they have the ball
more than line_m from our goal, the closest outfield player engages the carrier straight (and
may challenge whenever their player has the ball), the next chasers-1 close the carrier's
goal-side angle, everyone else except the keeper stands push_m higher. Off = upstream (inert
check required before any replay).

Method: `manager/situation_press.py press` (situation_replay tool), seeds 5161-5200 (40 matches,
new), every player game AI, both 0.95, our side compact. Snapshot each time they win the ball in
open play more than 50 m from our goal (>= 5 s apart, <= 12 per match); replay 10 s with the whole
team: no press vs set_press(3, 50 m, 10 m). All orders cleared before every arm.

Primary (press - none, per situation, averaged per match, mean ± SE over matches):
near_8m = mean number of our outfield players within 8 m of their ball carrier while they have it.

Pass mark: near_8m higher by more than 2.5 SE. Reported with no pass mark: ball won back within
10 s, distance from our goal where won, ball reaching our box area within 10 s (danger).

Decision: PASS -> pressing is a working team duty; next, a pressing style with its own signature.
FAIL -> find the rule that still holds the chasers back, fix, re-test.

## v2 (2026-12-08 03:10, before any replay)
Re-run of the passed check on the current engine (shim `engine_slide`: duty players also commit to
a sliding tackle within reach), new seeds 5161-5200. Same primary and pass mark. What we hope the
slide changes (reported, no pass mark): ball won back within 10 s and how far from our goal.
