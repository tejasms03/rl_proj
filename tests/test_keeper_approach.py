import numpy as np

from ppo.keeper import ApproachBonusHook, catch_point


class _Env:
    def __init__(self, raw):
        self.raw_list = [raw]


def _raw(keeper_x, team=-1, ball=(-0.7, 0.2, 0.1), direction=(0.0, 0.0, 0.0)):
    return {"left_team": [[keeper_x, 0.0]], "ball": list(ball), "ball_direction": list(direction),
            "ball_owned_team": team, "game_mode": 0}


def _step(h, raw):
    return h(_Env(raw), [raw], None, {"duty_ok": np.zeros(11)})[0]


def test_pays_for_closing_in_on_a_loose_opponent_ball():
    h = ApproachBonusHook(bonus=1.0, gamma=1.0)
    h.reset(None)
    assert _step(h, _raw(-1.0, team=1)) == 0.0          # they have it
    assert _step(h, _raw(-1.0)) == 0.0                  # loose: first step sets the baseline
    assert _step(h, _raw(-0.9)) > 0                     # closer -> positive
    assert _step(h, _raw(-1.0)) < 0                     # back off -> negative


def test_silent_after_our_own_touch():
    h = ApproachBonusHook(bonus=1.0, gamma=1.0)
    h.reset(None)
    _step(h, _raw(-1.0, team=0))
    assert _step(h, _raw(-1.0)) == 0.0 and _step(h, _raw(-0.9)) == 0.0


def test_catch_point_waits_for_a_high_ball_to_drop():
    px, _ = catch_point(_raw(-1.0, ball=(-0.7, 0.0, 6.0), direction=(-0.01, 0.0, 0.0)))
    assert px < -0.7                                    # meets it further along its flight
