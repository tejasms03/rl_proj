import numpy as np

from ppo.keeper import AngleBonusHook


class _Env:
    def __init__(self, raw):
        self.raw_list = [raw]


def _raw(keeper_y, ball_dx):
    return {"left_team": [[-1.0, keeper_y]], "ball": [-0.8, 0.0, 0.1], "ball_direction": [ball_dx, 0.0, 0.0],
            "game_mode": 0}


def _info():
    return {"duty_ok": np.zeros(11)}


def test_pays_on_the_angle_at_shot_start_only():
    h = AngleBonusHook(0.5)
    still, shot = _raw(0.0, 0.0), _raw(0.0, -0.02)
    info = _info()
    assert h(_Env(shot), [still], None, info)[0] == 0.5 and info["metrics"]["keeper/on_angle_at_shot"] == 1.0
    assert h(_Env(shot), [shot], None, _info())[0] == 0.0  # shot already under way


def test_nothing_by_the_post():
    h = AngleBonusHook(0.5)
    info = _info()
    assert h(_Env(_raw(0.03, -0.02)), [_raw(0.03, 0.0)], None, info)[0] == 0.0  # 2.5 m off the line
    assert info["metrics"]["keeper/on_angle_at_shot"] == 0.0
