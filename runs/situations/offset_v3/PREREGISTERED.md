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
superseded by the addendum below: module `manager/situation_offset3.py`, seeds 7721-7760). Per profile
(attacking, inverted, deep striker): PASS if the move along the ordered direction is more than 2.5
SE above 0 and the mean move ends within 3 m of the ordered offset. Control: home = none.

**Decision.** All three PASS → `set_position_offset` (v3 engine) goes to integration. Any FAIL →
reported with the result and its diagnosis; the lever goes to integration with that result
attached (no v4 in this job).

## Addendum (2026-12-08 13:42, before any counted v3 result was read): right players, new seeds

Tejas (13:40): the slot labels in `left_team_roles` are scrambled (`manager/slots.py` on
attack-run): 1 and 4 are the full-backs, 2 and 3 the centre-backs, 9 the striker. v1 and v2 moved
centre-backs (slot 3 as "LB", slot 2 as "deep striker"). v3 therefore tests the players Tejas asked
for, in a new module `manager/situation_offset3.py` (v1's module stays frozen):
- full-back **slot 1** (side a): home (0, 0), attacking (15, 0), inverted (5, −10);
- striker **slot 9**: deep striker (−15, 0);
- the full-back's outward side is taken in each trace from the wingers (side a = winger 8,
  side b = winger 10), not from slots 1/10.
**Seeds 7721-7760** replace 7681-7720 (an earlier start of the run may have used some of those on
the wrong players; they are discarded and not reused). Engine, trigger, window, measures and pass
mark otherwise as above. This addendum and the new module are frozen in `frozen.sha256`.
