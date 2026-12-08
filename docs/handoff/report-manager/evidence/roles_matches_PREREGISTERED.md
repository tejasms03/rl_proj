# Roles by real position, whole matches: pre-registration (2026-12-08, before any counted match)

**Why.** The shots-after-loss check (32 matches per arm, scratch, not counted) found centre-back 3
nearest the shot spot in about half of the shots against within 10 s of a loss, with centre-back 2
caught ahead of the ball about as often as a winger, and 6-7 m higher than centre-back 3 while
they have the ball. Cause, read in the engine: each player's off-the-ball routine
(`elizacontroller.cpp` ~315), default mindset (`AIfunctions.cpp` AI_GetPlayerMindSet), positioning
tweaks (`teamAIcontroller.cpp` mixup, side focus, defendFactor) and opponent repel come from the
scenario's role label, which does not match the formation spot: centre-back 2 has the CF label
(striker routine, mindset 1.0), striker 9 the CM label, mid 5 the CB label. Also, positioning read
the label only, so a Python mindset never changed how far a player drops (the anchors could not
work as meant).

**Engine change** (branch attack-run, lib_roles, `INERT: identical` against ops/local/inert_base.npz,
2 seeds x 1,500 steps): `set_position_roles(side, on)` takes the role of every role-driven rule
from the formation spot (back line by width: CB / LB / RB; -0.5..-0.05 DM; mids CM, wide LM/RM;
0.3..0.8 AM or LM/RM if wide; front CF). `set_mindset_positioning(side, on)`: a Python mindset
also drives side focus and how far he drops when we do not have it. Both off = upstream.

**Setup.** `manager/roles_matches.py`, whole matches as manager/slotfix_matches.py (compact, keeper
v3, game AI 0.95 v 0.95, opponent style from the seed, full time, stall breaker off), our side
only. Seeds 10801-10928 (128, not used before), every arm played on every seed. Arms: off; roles;
roles_mind (roles + mindset positioning + mindset 1.0 on 7, 8, 9, 10 and 0.25 on 6, 1, 4). Paired
by seed, mean ± SE over matches. Smoke on seed 6052 (not counted) before this file is frozen.

**Pass marks.**
- roles: (1) shots against vs off lower by more than 2 SE AND (2) xG for vs off not lower by more
  than 2 SE.
- roles_mind: (1) xG for vs roles higher by more than 2 SE AND (2) shots against vs roles not
  higher by more than 2 SE.
Reported, no mark: CB2 - CB3 height while they have the ball (roles - off; expected to shrink),
goal difference, goals, xG against, freezes.

**Decision.** roles PASS -> set_position_roles becomes the base for every style and for training;
every lever result is re-measured on top of it. roles FAIL -> trace where the shots against still
come from (same shots-after-loss check), fix, re-test. roles_mind PASS -> attacking styles use
mindset with anchors; FAIL -> the attacking side is diagnosed with the build-up measures
(time in their third, balls into the box, men in the box).
