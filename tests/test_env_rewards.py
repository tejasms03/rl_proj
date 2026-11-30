"""outfield.env reward terms (rewards.py) on hand-built views, and through the wrapper."""

import numpy as np
import pytest

from outfield.env import rewards as rw

N = 11


def raw(ball=(0.0, 0.0), owner=0, mode=0, score=(0, 0)):
    return {"ball": np.array([*ball, 0.1]), "ball_owned_team": owner, "game_mode": mode,
            "score": list(score)}


def present(n):
    p = np.zeros(N, bool)
    p[:n] = True
    return p


NAN = np.full(N, np.nan, np.float32)


def test_goal_is_the_same_per_agent_in_3v3_and_11v11_and_zero_for_absent():
    for n in (4, 11):
        r = rw.RewardTerms()(raw(), 0, present(n), +1, False, [], NAN)
        assert (r["goal"][:n] == 1.0).all() and not r["goal"][n:].any()
        assert set(r) == set(rw.KEYS)
        assert all(np.isfinite(v).all() and v.dtype == np.float32 for v in r.values())


def test_checkpoints_pay_once_per_episode_and_a_goal_pays_the_rest():
    t = rw.RewardTerms()
    p = present(4)
    total = 0.0
    for x in np.linspace(-0.5, 0.6, 30):  # our player carries the ball up the pitch
        total += t(raw((x, 0.0), owner=0), 0, p, 0, False, [], NAN)["checkpoint"][1]
    got = total
    assert 0.0 < got < 1.0
    for x in np.linspace(0.6, -0.5, 10):  # carrying it back pays nothing more
        assert t(raw((x, 0.0), owner=0), 0, p, 0, False, [], NAN)["checkpoint"][1] == 0.0
    assert t(raw((0.7, 0.0), owner=1), 1, p, 0, False, [], NAN)["checkpoint"][1] == 0.0, "their ball"
    rest = t(raw((1.0, 0.0), owner=-1), 0, p, +1, False, [], NAN)["checkpoint"][1]
    assert got + rest == pytest.approx(1.0)
    t.reset()
    assert t(raw((0.6, 0.0), owner=0), 0, p, 0, False, [], NAN)["checkpoint"][1] > 0, "reset: bands again"


def test_progression_follows_the_possession_memory_and_resets_on_a_change():
    t = rw.RewardTerms()
    p = present(4)
    t(raw((0.0, 0.0), owner=0), 0, p, 0, False, [], NAN)
    # 5.44 m forward while the dribbler is between touches (raw owner -1, memory still ours)
    r = t(raw((0.1, 0.0), owner=-1), 0, p, 0, False, [], NAN)
    assert r["progression"][1] == pytest.approx(0.002 * 5.44, rel=1e-3)
    r = t(raw((0.3, 0.0), owner=1), 1, p, 0, False, [], NAN)  # they win it
    assert r["progression"][1] == 0.0
    r = t(raw((0.2, 0.0), owner=0), 0, p, 0, False, [], NAN)  # ours again: new baseline
    assert r["progression"][1] == 0.0
    r = t(raw((0.25, 0.0), owner=0), 0, p, 0, False, [], NAN)
    assert r["progression"][1] > 0


def test_turnover_only_in_our_third():
    t = rw.RewardTerms()
    p = present(4)
    t(raw((-0.5, 0.0)), 0, p, 0, False, [], NAN)
    assert t(raw((-0.5, 0.0), owner=1), 1, p, 0, False, [], NAN)["turnover"][1] == pytest.approx(-0.03)
    t.reset()
    t(raw((0.2, 0.0)), 0, p, 0, False, [], NAN)
    assert t(raw((0.2, 0.0), owner=1), 1, p, 0, False, [], NAN)["turnover"][1] == 0.0


def test_shot_quality_on_left_foot_only_and_xg_shape():
    t = rw.RewardTerms()
    p = present(4)
    pressed = [{"slot": 1, "button": "shot", "event": "pressed"}]
    left = [{"slot": 1, "button": "shot", "event": "left_foot"}]
    passed = [{"slot": 1, "button": "short_pass", "event": "left_foot"}]
    assert t(raw((0.8, 0.0)), 0, p, 0, False, pressed, NAN)["shot_quality"][1] == 0.0
    assert t(raw((0.8, 0.0)), 0, p, 0, False, passed, NAN)["shot_quality"][1] == 0.0
    near = t(raw((0.8, 0.0)), 0, p, 0, False, left, NAN)["shot_quality"][1]
    far = t(raw((0.3, 0.0)), 0, p, 0, False, left, NAN)["shot_quality"][1]
    wide = t(raw((0.8, 0.3)), 0, p, 0, False, left, NAN)["shot_quality"][1]
    assert near > far > 0 and near > wide > 0
    assert rw.xg(43.4, 0.0) == pytest.approx(0.22, abs=0.03)  # 11 m, central


def test_result_at_the_whistle_and_duty_is_nan_safe():
    t = rw.RewardTerms()
    p = present(4)
    assert t(raw(score=(2, 1)), 0, p, 0, True, [], NAN)["result"][1] == 1.0
    assert t(raw(score=(1, 1)), 0, p, 0, True, [], NAN)["result"][1] == 0.0
    assert t(raw(score=(0, 1)), 0, p, 0, False, [], NAN)["result"][1] == 0.0, "only at the whistle"
    duty = np.array([np.nan, 1.0, 0.0, np.nan] + [1.0] * 7, np.float32)
    r = t(raw(), 0, p, 0, False, [], duty)["duty"]
    assert r[1] == rw.DUTY_BONUS and r[0] == r[2] == r[3] == 0.0 and not r[4:].any()
