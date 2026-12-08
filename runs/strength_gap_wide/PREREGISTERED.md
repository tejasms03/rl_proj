# Strength-gap test, wide band: pre-registration (2026-12-08, before any match)

Replaces runs/strength_gap (both teams 0.65-1.0; stopped at 206/840 matches, not read).
Same design, wider band so the largest gap is 0.45.

Question: does the best style for our team (game AI + keeper v3) change with the strength gap?
Both levels lie in 0.5-0.95. Gaps (ours - theirs): -0.45 (0.5 v 0.95), -0.2 (0.625 v 0.825),
0 (0.725 v 0.725), +0.2 (0.825 v 0.625), +0.45 (0.95 v 0.5). Opponent style drawn from the seed.

Main: 7 styles x 5 gaps x seeds 6001-6024 (840 matches). Overall best = best mean GD over all
gaps. For each gap, the best style on the main seeds; where it is not the overall best, it is
played against the overall best on sealed seeds 6101-6124 (paired).

Pass: at one gap or more, that gap's best style beats the overall best on the sealed seeds by
more than 2 SE (paired, mean ± SE over 24 matches). Otherwise FAIL.

Sanity (not the pass mark): GD should rise with the gap; if flat, nothing else is read.

Meaning: PASS = the best style depends on the gap; the manager (trained with both levels drawn
per match from 0.5-0.95) has something to adapt to. FAIL = one style wins at every gap.
