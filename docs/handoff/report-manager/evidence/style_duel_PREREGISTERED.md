# Style duel: pre-registration (2026-12-08, before any counted match)

Why: round 1 (runs/style_counter, 784 matches, team shape only) found one style (compact) best
against nearly every opponent: picking a style per opponent gained -0.05 ± 0.07 goals, then
-0.03 ± 0.04 on sealed seeds, so a manager had nothing to learn. Round 2 adds per-player levers.
Question: do the round-2 styles play the way they are meant to, and does the best style now depend
on the opponent?

Styles (`manager/styles2.py`, names Tejas's):
- compact: the round-1 base (deep shape, no levers). Reference.
- haramball: compact shape, narrow (defence width 0.45); CB 4 man-marks their CF; both CBs clear
  long under pressure (stopper); no press.
- gegenpressing: high line (defence own-half 0.30, offence 0.35); press (3 hunters inside 50 m of
  their goal, rest push 10 m, back line covers, no slides); both CBs keep the ball (ball-player).
- kamikaze: high and wide (defence own-half 0.35, offence 0.20, offence width 1.0); press; mindset
  1.0 (play as a striker) on RM, CF, the three CMs and LM.

Method: `manager/style_duel.py`. All 22 players game AI (engine keepers both sides), both 0.95,
full match, engine shim engine_census (inert check passed). Every ordered pair of the 4 styles on
every seed (16 matches per seed), seeds 9301-9332 (32 seeds, 512 matches). Smoke (seed 6030, not
counted) before this file.
All comparisons paired by seed; SE over seeds (each seed's value is first averaged over its matches).

Check 1, does each style play its way (style minus compact, same opponent, same seed, both sides):
- haramball: defending width narrower by > 2.5 SE, AND xG against lower than gegenpressing's and
  than kamikaze's by > 2.5 SE each.
- gegenpressing: mean regain position (m from own goal) higher by > 2.5 SE, AND regains in their
  half per match higher by > 2.5 SE.
- kamikaze: shots per match higher by > 2.5 SE.
A style that fails check 1 is not judged as a style in check 2's conclusions (reported, flagged).

Check 2, who beats whom: matrix of xG difference (primary) and goal difference per pairing, each
unordered pair pooled over both sides.

Check 3, does the best style depend on the opponent (the round-1 failure): cross-fitted. Pick on
even seeds the best fixed style (highest mean xG difference over all 4 opponents) and the best
response to each opponent; score both on odd seeds; and the reverse. Gain = best-response minus
best-fixed, xG difference per match, averaged over the two folds, SE over seeds.
PASS: gain > 2 SE. Goal difference reported alongside, no pass mark.

Sanity (must hold, else the run is suspect): same style both sides, xG difference (left - right)
within 2 SE of 0, pooled over the 4 mirrors.

Decision: check 3 PASS -> the manager has something to learn; style tests extend to Aniketh's styles
and the manager is trained on these styles. FAIL -> one style still beats everything; report which,
and the next lever work targets the matchups where a counter-style comes closest.
