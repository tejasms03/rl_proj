# Sweep + 1v1 rush vs the engine's own keeper, one machine: pre-registration (2026-12-08, before any match)

Code: manager/sweep_full.py (uses manager/sweep.py's rule unchanged). Run on Bernard's machine.

Rule: keeper v3 plays as usual. Sweep: a loose ball on the ground (below 2 m) heading in behind our
deepest outfield player, within 35 m of our goal line, that the keeper reaches at least 0.3 s before
their nearest player (sprint speed 8 m/s, 0.3 s start-up): he sprints to it and clears long. Rush:
their player has the ball in our half within 25 m of our goal line and none of our outfield players
is closer to our goal: the keeper sprints at where the carrier will be 0.3 s ahead, handing back to
keeper v3 within 1.5 m.

Arms (same machine, paired by seed): "off" keeper v3 alone; "rule" v3 + sweep + rush; "engine" the
game's own AI keeper every step (its built-in 1v1 come-out; tests whether an engine-side keeper
does what our rule is meant to). 7 styles x seeds 8001-8032 x 3 arms = 672 matches. Both teams game AI at 0.95, our style fixed all match, opponent style from the seed.

Q1 (does it help?): goals against, on minus off, paired, mean ± SE over the 32 seeds. PASS = lower
by > 2 SE for at least one style AND no style higher by > 2 SE.
Q2 (does it change the answer from compact?): with rush on, each style's GD minus compact's GD,
paired. PASS = some style beats compact by > 2 SE; then the sealed re-check (seeds 8101-8132,
`sealed` phase) must show the same style ahead by > 2 SE before anyone uses it. Otherwise FAIL.

Q3 (does the engine keeper help?): as Q1 with "engine" in place of "rule".
Q4 (does the engine keeper change the answer?): as Q2 with "engine" in place of "rule", same sealed
re-check.
Not part of this test: re-enabling the engine's disabled keeper run-to-ball code
(goalie_default.cpp ~170): it calls CalculateBestAchievableTarget, which isn't defined anywhere in
the engine, so it's new C++ work, not a switch. Only worth it if Q3 passes.

Not changed after seeing results: the rule's constants, the seeds, these marks.
