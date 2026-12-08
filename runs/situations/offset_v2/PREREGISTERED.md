# Position-offset test v2, situation check: pre-registration (2026-12-08, before any counted replay)

**Why.** v1 (runs/situations/offset, seeds 7601-7640): attacking PASS, but inverted (3.5 m from
the spot) and deep striker (3.6 m) FAIL: the support force field, built around the player's real
position, diluted the offset to 65-90%. Planned in v1's pre-registration: fix the engine, re-test
as v2 on seeds 7641-7680.

**Engine change (branch `lever-offset`, commit 1e54fcc).** A player with a position offset plays
exactly as his un-offset self, shifted by the full offset: in the three off-the-ball strategies
(`default_off/mid/def.cpp`) his formation spot is taken without the offset; the support field,
laziness and the position bias are computed from his un-offset place (real position minus the
offset); the offset vector is added at the end. Formation spot, defensive component and offside
trap as upstream. No offset = upstream: `INERT: identical` against Aniketh's attack-run reference
(2 seeds × 1,500 steps). Engine `ops/local/engine_offset2` (pinned build of 1e54fcc).

Two fixes were tried on spare seeds 7690-7691 before this one (not counted): adding the offset
after the support field with no laziness / offside trap overshot about 2× (attacking +27 m), and
the translation without the laziness / bias change overshot attacking to +18.5 m.

**Setup, measures, pass mark: identical to v1** (runs/situations/offset/PREREGISTERED.md; module
`manager/situation_offset.py` unchanged, run through `manager/situation_offset2.py` into
`runs/situations/offset_v2`). Seeds 7641-7680 (40 matches). Per profile (attacking, inverted, deep
striker): PASS if the move along the ordered direction is more than 2.5 SE above 0 and the mean
move ends within 3 m of the ordered offset. Control: home = none (no move). Reported, no mark:
per-moment distance; the RB not moving for dy (v1 diagnostic) is not re-tested here.

**Decision.** All three PASS → `set_position_offset` (v2 engine) is usable in styles. Any FAIL →
report it with the diagnosis; no v3 in this job.
