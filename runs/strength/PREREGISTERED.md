# Strength test: pre-registration (2026-12-07, before any match)

Question: when our team (game AI at 0.5 + keeper v3) faces a weaker or stronger opponent (game AI
at 0.3 / 0.4 / 0.5 / 0.6 / 0.7, style drawn from the seed), does the best style change?

Main: 7 styles x 5 levels x seeds 6001-6024 (840 matches). Overall best = best mean GD over all
levels. For each level, the best style on the main seeds; where it is not the overall best, it is
played against the overall best on sealed seeds 6101-6124 (paired).

Pass: at one level or more, that level's best style beats the overall best on the sealed seeds by
more than 2 SE (paired, mean ± SE over 24 matches). Otherwise FAIL.

Sanity (not the pass mark): GD should fall as the opponent level rises; if it is flat, the
strength setting is not reaching the engine and nothing else is read.

Meaning: PASS = the manager has a reason to adapt to the opponent's strength: train it on random
opponent strength (N(0.5, 0.15) clipped to 0.2-0.8). FAIL = one style wins at every strength;
training on random strength still teaches it to cope, but switching is not expected to pay.
