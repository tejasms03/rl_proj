# Tight-marking situation check v4 (right players): pre-registration (2026-12-08, before any counted replay)

Why v4: the scenario's role labels do not match where players play (manager/slots.py; checked from
the engine's formation entries and whole-match positions). v1-v3 ordered slot 4 (a full-back) to
mark their slot 2 (their centre-back). v3's PASS (4.2 ± 0.26 m) measured the wrong pair.

Method: `manager/situation_marking4.py` = v3 (trigger, arms, measure) with our centre-back slot 2
marking their striker slot 9. New seeds 10001-10040 (40 matches), engine lib_slotfix (inert check
passed), all game AI, both 0.95, compact. Smoke (seed 6050, not counted) before this file.

Pass mark (both, as v3): (1) dist_3s_on_m, marking - none, lower by more than 2.5 SE (per
situation, averaged per match, mean ± SE over matches); (2) mean dist_3s_on_m with the order under
5 m. within_3m reported with no pass mark. The tool's printed header is not the verdict.

Decision: PASS -> marking works on the real striker; it goes into Haramball (CB 2 marks their 9).
FAIL -> trace far cases, find the engine rule, fix, re-test.
