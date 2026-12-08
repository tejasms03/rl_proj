# Tight-marking situation check v2: pre-registration (2026-12-08, before any replay)

Why v2: v1 (runs/situations/marking_tight) cut the CB-striker distance 25.0 -> 14.6 m but failed
the "under 5 m" mark. Two causes: (a) three more engine rules undid the marking position (the
offside-line pull, laziness slowing a player far from the ball, a slow fading-possession blend);
fixed for ordered markers (engine build lib_mark2); (b) the v1 measure averaged from the moment
they won the ball, when the marker starts ~25 m away and needs ~3 s to arrive; in a match the
order stays on all game. Smoke test of the fix (3 matches, 18 situations, not counted here):
mean 13.1 m from the start, within 3 m 27%.

Method: `manager/situation_marking2.py` (v1 setup and arms), seeds 5001-5030 (30 matches, new),
engine lib_mark2 (inert check required first). Measure from 3 s after the snapshot to 10 s, on
steps where they have the ball: CB-striker distance (dist_3s_on_m), share within 3 m.

Pass mark (both): (1) dist_3s_on_m, marking - none, lower by more than 2.5 SE (per situation,
averaged per match, mean ± SE over matches); (2) mean dist_3s_on_m with the order under 5 m.
Within 3 m and distance over the last 2 s reported with no pass mark.

Decision: PASS -> marking is a working duty. FAIL -> trace the marker step by step, find the
rule still pulling him off, fix, re-test.
