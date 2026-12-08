# Sweeping rule: pre-registration (2026-12-08, before any match)

Rule: manager/sweep.py (a hand-written layer on keeper v3: when a loose ground ball is in behind
our outfield line, within 35 m of our goal, and the keeper reaches its path at least 0.3 s before
their nearest player, he sprints to it and clears long; otherwise keeper v3 plays).

Setup: our side and the opponent both game AI at 0.95 (AIManagerEnv defaults), our style fixed
all match, opponent style drawn from the seed. All 7 of our styles x seeds 8001-8032 x sweep
off/on = 448 matches.

Question 1 (does the rule help?): per style, goals against with sweep on minus off, paired by
seed, mean ± SE over 32 matches. Safety: no style concedes more with sweep on by > 2 SE.

Question 2 (does it change the answer from compact?): with sweep on, each style's GD minus
compact's GD, paired by seed. PASS: some style beats compact by > 2 SE. Otherwise FAIL (compact
stays the base). Exploratory: whether the gap to compact shrinks for the high-line styles
(default, press_high) with sweep on vs off.

No sealed seeds this round; a PASS gets a sealed re-check on seeds 8101-8132 before it is used.
