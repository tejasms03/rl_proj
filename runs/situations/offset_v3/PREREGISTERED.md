# Position-offset test v3, situation check: pre-registration (2026-12-08, before any counted replay)

**Why.** v2 (runs/situations/offset_v2, seeds 7641-7680): deep striker PASS, attacking (3.9 m from
the spot) and inverted (3.7 m) FAIL. Diagnosis after the run: the shortfall shrinks the longer we
keep the ball (attacking +9.5 / +11.4 / +13.1 m for 0-3 / 3-6 / 6-7 s kept); the engine scaled the
attack offset by its slow possession estimate (`possessionBias`). v2's pre-registration said no v3
in that job; decided 2026-12-08 13:38 by Aniketh to do v3 so the lever is finished before
integration.

**Engine change (branch `lever-offset`, on top of v2).** In
`TeamAIController::GetAdaptedFormationPosition` the attack offset applies while our team
actually has the ball (`HasPossession`, them not), the defend offset while they do, and the last of
the two while it is loose; the switch is reset from actual possession whenever
`set_position_offset` sets or clears offsets (it is not in get_state/set_state). v2's translation
(support field, laziness, position bias from the un-offset place) unchanged. No offset = upstream:
inert check required before the run. Engine `ops/local/engine_offset3`.

**Setup, measures, pass mark: identical to v1 and v2** (runs/situations/offset/PREREGISTERED.md;
module `manager/situation_offset.py` unchanged, run through `manager/situation_offset3.py` into
`runs/situations/offset_v3`). Seeds 7681-7720 (40 matches), not used before. Per profile
(attacking, inverted, deep striker): PASS if the move along the ordered direction is more than 2.5
SE above 0 and the mean move ends within 3 m of the ordered offset. Control: home = none.

**Decision.** All three PASS → `set_position_offset` (v3 engine) goes to integration. Any FAIL →
reported with the result and its diagnosis; the lever goes to integration with that result
attached (no v4 in this job).
