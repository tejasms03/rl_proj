# Marking check: pre-registration (2026-12-07, before any match)

Question: does a forced man-marking order (engine patch `set_marking`) change what the ordered
player does?

Setup: `manager/marking_check.py`; compact all match, keeper v3, AI outfield 0.95 vs AI 0.95
(opponent style from the seed), seeds 4001-4032, each played twice: no order vs our centre-back
(left slot 4) ordered to mark their striker (right slot 2, their only CF) for the whole match.
Paired by seed. Measured only while they have the ball in open play (game_mode 0, ball owned by
the right team): the CB's mean distance to the striker per match (m), and the share of those steps
within 3 m. Control (done first): the patch is inert when unused, positions identical to the
unpatched engine with every player AI (seeds 1 and 2, 1500 steps, 0.95 both sides).

Pass mark: the CB-striker distance with the order is lower than without by more than 2 SE
(paired, mean ± SE over the 32 matches). The share within 3 m and the goal difference are
reported with no pass mark.

Decision: PASS -> build the manager's marking head (step 3). FAIL -> stop and report; no head.
