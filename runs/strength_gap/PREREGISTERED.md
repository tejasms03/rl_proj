# Strength-gap test: pre-registration (2026-12-08, before any match)

Replaces runs/strength (us fixed at 0.5; stopped unfinished, not read).

Question: does the best style for our team (game AI + keeper v3) change with the strength gap
between the teams? Both teams' levels lie in 0.65-1.0 (1.0 = the strongest the game allows).
Gaps (ours - theirs): -0.35 (0.65 v 1.0), -0.15 (0.75 v 0.9), 0 (0.825 v 0.825),
+0.15 (0.9 v 0.75), +0.35 (1.0 v 0.65). Opponent style drawn from the seed.

Main: 7 styles x 5 gaps x seeds 6001-6024 (840 matches). Overall best = best mean GD over all
gaps. For each gap, the best style on the main seeds; where it is not the overall best, it is
played against the overall best on sealed seeds 6101-6124 (paired).

Pass: at one gap or more, that gap's best style beats the overall best on the sealed seeds by
more than 2 SE (paired, mean ± SE over 24 matches). Otherwise FAIL.

Sanity (not the pass mark): GD should rise with the gap; if flat, the levels are not reaching the
engine and nothing else is read.

Meaning: PASS = train the manager with both teams' levels drawn per match from 0.65-1.0.
FAIL = one style wins at every gap; switching is not expected to pay.
