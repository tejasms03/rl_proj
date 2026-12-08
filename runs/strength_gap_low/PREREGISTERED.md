# Strength-gap test, weak band: pre-registration (2026-12-08, before any match)

Same design as runs/strength_gap/PREREGISTERED.md (both teams 0.65-1.0, run on the main Mac), with
weaker teams, run on a second machine. Code: manager/strength_test_low.py (a copy of
strength_test.py; only OUT, PAIRS, seeds and text differ).

Question: does the best style for our team (game AI + keeper v3) change with the strength gap
when both teams are weak? Both levels lie in 0.3-0.65. Gaps (ours - theirs): -0.35 (0.3 v 0.65),
-0.15 (0.4 v 0.55), 0 (0.475 v 0.475), +0.15 (0.55 v 0.4), +0.35 (0.65 v 0.3). Opponent style
drawn from the seed.

Main: 7 styles x 5 gaps x seeds 7001-7024 (840 matches). Overall best = best mean GD over all
gaps. For each gap, the best style on the main seeds; where it is not the overall best, it is
played against the overall best on sealed seeds 7101-7124 (paired).

Pass: at one gap or more, that gap's best style beats the overall best on the sealed seeds by
more than 2 SE (paired, mean ± SE over 24 matches). Otherwise FAIL.

Sanity (not the pass mark): GD should rise with the gap; if flat, the levels are not reaching the
engine and nothing else is read.

Meaning, read together with the strong band: the best style changes with the gap in either band
= the manager has something to adapt to.
