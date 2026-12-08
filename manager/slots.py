"""Where each observation slot really plays (2026-12-08). Same for both teams in 11_vs_11_stochastic.

The scenario's role labels (left_team_roles) do NOT match the spots: the engine takes each
player's formation spot from its built-in 4-3-3 by list order (data/teamdata.cpp) and the role
from the scenario, so e.g. slot 2 is labelled CF but plays centre-back. Checked from the engine's
own formation entries (GRF_LOG_FORMATION, build lib_slotfix) and from mean positions over whole
matches (seeds 6040-6042, both teams, attacking and defending). Always pick players from here,
never from the role labels.

Sides: "a" = the side of formation y > 0 (slots 1, 5, 8), "b" = y < 0 (slots 4, 7, 10).
"""
GK = 0
FULLBACK_A, CB_A, CB_B, FULLBACK_B = 1, 2, 3, 4
BACK_FOUR = (1, 2, 3, 4)
CENTRE_BACKS = (2, 3)
FULLBACKS = (1, 4)
HOLDING_MID = 6
MIDS = (5, 7)                  # 5 on side a, 7 on side b
WINGER_A, STRIKER, WINGER_B = 8, 9, 10
FRONT_THREE = (8, 9, 10)
WINGERS = (8, 10)
OVERLAP_PAIRS = {WINGER_A: FULLBACK_A, WINGER_B: FULLBACK_B}   # winger -> full-back behind him
