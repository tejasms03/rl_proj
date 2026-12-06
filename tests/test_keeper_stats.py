"""SaveTracker on hand-made game states (x: our goal line at -1, posts at y = ±0.044)."""

import numpy as np

from ppo.keeper_stats import SaveTracker, summarise


def raw(ball, direction, team=-1, player=-1, keeper=(-1.0, 0.0), against=0, mode=0):
    return {"ball": np.array([*ball, 0.1]), "ball_direction": np.array([*direction, 0.0]),
            "ball_owned_team": team, "ball_owned_player": player,
            "left_team": np.array([keeper]), "score": [0, against], "game_mode": mode}


def run(seq):
    t, events = SaveTracker(), []
    for r in seq:
        events += t.update(r)
    return events


SHOT = [raw((-0.7, 0.0), (0.0, 0.0), team=1, player=9),      # their striker has it
        raw((-0.8, 0.0), (-0.03, 0.0))]                       # struck: on target, 6-7 steps out


def test_goal():
    assert run(SHOT + [raw((-0.9, 0.0), (-0.03, 0.0)), raw((-1.02, 0.0), (-0.03, 0.0), against=1)]) == ["goal"]


def test_catch_is_a_save():
    assert run(SHOT + [raw((-0.97, 0.0), (0.0, 0.0), team=0, player=0)]) == ["save"]


def test_parry_near_keeper_is_a_save_far_away_is_a_block():
    parry = raw((-0.98, 0.01), (0.02, 0.03))                  # turns away, ~1 m from the keeper
    assert run(SHOT + [parry]) == ["save"]
    block = raw((-0.85, 0.0), (0.02, 0.0))                    # turns away 8 m out
    assert run(SHOT + [block]) == ["blocked"]


def test_our_back_pass_is_not_a_shot():
    seq = [raw((-0.7, 0.0), (0.0, 0.0), team=0, player=4), raw((-0.8, 0.0), (-0.03, 0.0)),
           raw((-0.97, 0.0), (0.0, 0.0), team=0, player=0)]
    assert run(seq) == []


def test_summary():
    s = summarise({"goal": 1, "save": 3, "blocked": 2})
    assert s["shots_on_target"] == 4 and s["save_pct"] == 75.0
