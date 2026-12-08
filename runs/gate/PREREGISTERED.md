# Gate test: pre-registration (2026-12-07, written before any match)

Question: on the manager's team (game AI outfield at 0.95, keeper of record v3 in goal), does
switching the AI team's style by score state beat playing compact all match?

Setup: `manager/ai_env.py` (commit dd8abc2), `manager/gate_test.py`. Opponent: game AI 0.95, one
style per match drawn from the match seed (same for every policy on a seed).

Policies on main seeds 1-64: compact all match, and 18 single-state rules "play X while
leading / level / losing, compact otherwise" (X = each of the 6 other styles).

Pick: for each score state, the style with the highest mean paired gain over compact on seeds
1-64; compact if none is above 0. The combined rule is the confirmed rule.

Pass mark: the confirmed rule beats compact all match on sealed seeds 65-128 by more than 2 SE
(paired by seed, mean ± SE over the 64 matches). If the confirmed rule is compact, FAIL.

Diagnostic only (not the pass mark): cross-fitted per-state gains (pick on even seeds, score on
odd, and the reverse).

What each outcome means (frozen plan): PASS = there is a gain from switching for the manager to
find; FAIL = training still runs, the expected result is a manager that plays roughly compact,
and the final report says so.
