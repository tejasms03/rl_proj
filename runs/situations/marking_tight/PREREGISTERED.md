# Situation replay, tight man-marking (engine fix): pre-registration (2026-12-08, before any replay)

Why: the whole-match marking check (runs/marking) failed: an ordered CB stayed ~24 m from their
striker, because the engine only tightens a marker near goal (24 m from goal for the ball
carrier, 8 m otherwise) and otherwise keeps him at his formation spot. Engine change (Tejas's
logic): a player given a marking order from Python stands 1.5 m goal-side of his man wherever
the man is, while they have the ball (blended back to his normal job as our possession grows).
No order = upstream (inert check required before any replay).

Method: `manager/situation_marking.py` (situation_replay tool), seeds 4891-4920 (30 matches,
new), every player game AI, both 0.95, our side compact. Snapshot each time they win the ball in
open play (>= 5 s apart, <= 12 per match); replay 10 s with the whole team: no order vs our left
CB (slot 4) ordered to mark their striker (right slot 2). All orders cleared before every arm.
Measure, over the replay steps while they have the ball: CB-striker distance (m), share within
3 m.

Pass mark (both): (1) distance, marking - none, lower by more than 2.5 SE (per situation,
averaged per match, mean ± SE over matches); (2) mean distance with the order under 5 m
(averaged per match, then over matches). Share within 3 m reported with no pass mark.

Decision: PASS -> marking is a working duty (e.g. "man-mark their playmaker"). FAIL -> diagnose
which rule still pulls him away, fix, re-test.
