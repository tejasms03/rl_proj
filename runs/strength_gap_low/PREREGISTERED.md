# Strength-gap test, wide band: pre-registration (2026-12-08, before any match)

Same design as runs/strength_gap/PREREGISTERED.md (both teams 0.65-1.0, run on the main Mac), with
a wider band (largest gap 0.45), run on a second machine. Code: manager/strength_test_low.py (a
copy of strength_test.py; only OUT, PAIRS, seeds and text differ).

Question: does the best style for our team (game AI + keeper v3) change with the strength gap?
Both levels lie in 0.5-0.95. Gaps (ours - theirs): -0.45 (0.5 v 0.95), -0.2 (0.625 v 0.825),
0 (0.725 v 0.725), +0.2 (0.825 v 0.625), +0.45 (0.95 v 0.5). Opponent style drawn from the seed.

Main: 7 styles x 5 gaps x seeds 7001-7024 (840 matches). Overall best = best mean GD over all
gaps. For each gap, the best style on the main seeds; where it is not the overall best, it is
played against the overall best on sealed seeds 7101-7124 (paired).

Pass: at one gap or more, that gap's best style beats the overall best on the sealed seeds by
more than 2 SE (paired, mean ± SE over 24 matches). Otherwise FAIL.

Sanity (not the pass mark): GD should rise with the gap; if flat, nothing else is read.

Meaning, read together with the main Mac's band: the best style changes with the gap in either
band = the manager has something to adapt to.
