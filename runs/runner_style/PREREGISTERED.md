# Runner x style test: pre-registration (2026-12-08, before any match)

Question: once the named runner is available, is compact still the best structure at every
strength gap, and does a runner help a wide shape more than a compact one?

Setup: `manager/runner_style_test.py`. Our side: game AI outfield, keeper v3, one of the 7 team
styles (default, deep_block, compact, narrow, wide, press_low, press_high) fixed all match, with
no runner named or the left winger (slot 10) named as the runner all match (`set_runner`).
Strength gap (our level - theirs): -0.3 (0.65 v 0.95), 0 (0.95 v 0.95), +0.3 (0.95 v 0.65).
Their style is drawn from the seed (same opponent for every arm on a seed). Main seeds 4601-4632:
7 x 2 x 3 x 32 = 1,344 matches. Stall breaker on if the stall breaker v2 check passed, else
off, the same for every match. The press bundle is not in this test (its signature is not
checked yet).

Measure (changed 2026-12-08 02:10, before any match, because goal difference is too noisy for 32
pairs, SE about 0.2 goals): xG difference per match (our xG - their xG, the project's xG table),
paired by seed. Goal difference is reported too, with no pass mark. A comparison leaves out a seed where either
of its two matches stalled (the env ends a frozen match).

Q1 pass mark: a style + runner beats compact + runner at a gap if its xG difference is higher
by more than 2 SE on the main seeds AND again by more than 2 SE on 64 sealed seeds (4701-4764,
same gap, played only for main-seed winners). 18 comparisons (6 styles x 3 gaps), so about one
main-seed fluke is expected; only sealed-confirmed winners count. No confirmed winner: compact +
runner stays the base at every gap.

Q2 pass mark (wide fails because it has no runners): at a gap, the runner's gain in xG
difference for wide (wide + runner - wide) is bigger than for compact (compact + runner -
compact) by more than 2 SE (paired by seed, main seeds). Judged per gap.

Reported with no pass mark: every arm's xG and goal difference, the runner's effect on xG
difference, goal difference and xG for, for each style at each gap, stall count.

Decision: Q1 PASS -> the manager's choice of structure depends on the gap (a reason to train a
manager on gap). Q1 FAIL -> compact + runner fixed; round 2 continues with per-player styles.
