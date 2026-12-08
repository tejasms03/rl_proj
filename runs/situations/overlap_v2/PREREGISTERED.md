# Overlapping full-back v2 (real pairs), situation check: pre-registration (2026-12-08, before any counted replay)

**Why.** Tejas (13:40): the slot labels in `left_team_roles` are scrambled (`manager/slots.py` on
attack-run). v1 (runs/situations/overlap, PASS) paired centre-back 3 with winger 10 and holding
mid 6 with full-back 1, so it did not test a full-back overlap. The engine lever `set_overlap`
(commit 3199905) takes any slots and is unchanged; only the pairs change.

**Setup.** `manager/situation_overlap2.py` (v1's module with `PAIRS` = {8: 1, 10: 4}, the
`OVERLAP_PAIRS` of manager/slots.py: winger 8 → full-back 1, winger 10 → full-back 4); trigger,
arms, measures and window exactly as v1 (runs/situations/overlap/PREREGISTERED.md): trigger = winger
8 or 10 receives in their half in open play; arms none vs overlap (both pairs); primary
`fb_gain_3s_m` of the paired full-back. Engine `ops/local/engine_overlap` (inert-checked). Seeds
7801-7840 (40 matches, not used before).

**Pass mark (as v1, agreed with Tejas).** `fb_gain_3s_m`, overlap − none, higher by more than 2.5
SE → PASS. Secondary, no mark: `fb_ahead_5s`. Reported per arm: free kicks, passes to the full-back,
crosses, xG, xG against, ball lost. Judged against this file, not the tool's printed header.

**Decision.** PASS → whole matches v2 (runs/overlap_v2). FAIL → reported with a diagnosis.
