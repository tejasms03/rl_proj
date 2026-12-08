# Overlapping full-back v2 (real pairs), whole matches: pre-registration (2026-12-08, before any counted match)

**Why.** As runs/situations/overlap_v2: v1 (runs/overlap) used the wrong players (centre-back 3,
holding mid 6). v2 uses manager/slots.py pairs: full-back 1 behind winger 8, full-back 4 behind
winger 10.

**Setup.** `manager/overlap_check2.py`, as v1 (`manager/overlap_check.py`): `ai_env.play_fixed`,
compact all match, keeper v3, game AI 0.95 v 0.95, opponent style from the seed, full time, stall
breaker off; arms off / overlap (pairs re-set at each manager decision; the original `_apply`
wrapped once per process); engine `ops/local/engine_overlap`. Seeds 7841-7968 (128, not used
before), every arm played. Paired by seed, mean ± SE over matches.

**Pass mark (as v1).** Shots against, overlap − off: not higher by more than 2 SE → PASS.
Reported, no mark: xG against, xG for, goal difference, goals against, freezes. Leak check: overlap
differs from off on xG in most of the 128 seeds.

**Decision.** PASS → the overlap (real pairs) goes to integration. FAIL → reported with the cost.
Run only after the v2 situation check has passed.
