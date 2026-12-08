# Tight-marking situation check v3: pre-registration (2026-12-08 03:45, before any replay)

Why v3: v2 FAILED only on (2), mean 6.6 m with the order (24.1 m without), pulled up by 36 of 297
situations over 15 m. Traced all 36 (marking arm, engine lib_mark2): 24 had their striker in his
own half for most of the measured time (the marker holds; he does not follow into their half),
23 ran on past a restart; seed 5002 step 906 (25.8 m) was the centre-back intercepting, us scoring,
then their kick-off. The measure, not the marker, made most of these. No engine change.

Method: `manager/situation_marking3.py` (v1 setup and arms), new seeds 5301-5340 (40 matches),
engine shim engine_slide (current build; inert check passed for it). Measure from 3 s after the
snapshot, on steps where they had the ball last, open play, their striker in our half (raw x < 0),
stopping at the first restart or goal: CB-striker distance (dist_3s_on_m), share within 3 m.

Pass mark (both, as v2): (1) dist_3s_on_m, marking - none, lower by more than 2.5 SE (per
situation, averaged per match, mean ± SE over matches); (2) mean dist_3s_on_m with the order
under 5 m. Within 3 m reported with no pass mark.

Decision: PASS -> marking is a working duty. FAIL -> trace the remaining far cases (striker in our
half, no restart), find the rule, fix in the engine, re-test.
