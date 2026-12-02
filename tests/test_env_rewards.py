"""outfield.env reward terms (rewards.py) on hand-built views, and through the wrapper."""

import numpy as np
import pytest

from outfield.env import rewards as rw

N = 11


def raw(ball=(0.0, 0.0), owner=0, mode=0, score=(0, 0), ours=((-1.0, 0.0), (0.0, 0.0))):
    return {"ball": np.array([*ball, 0.1]), "ball_owned_team": owner, "game_mode": mode,
            "score": list(score), "left_team": np.array(ours, float)}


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


def test_advance_rises_linearly_per_metre_pays_once_and_never_beats_a_goal():
    t = rw.RewardTerms()
    p = present(4)
    xs = np.linspace(-0.2, 0.95, 47)  # our player carries it from our half to near their goal
    paid = [t(raw((x, 0.0), owner=0), 0, p, 0, False, [], NAN)["advance"][1] for x in xs]
    assert paid[0] == 0.0 and sum(paid[:5]) == 0.0, "nothing behind the centre spot"
    gains = np.array(paid[9:])  # equal steps past halfway: each pays more than the last, linearly
    assert (np.diff(gains) > 0).all()
    np.testing.assert_allclose(np.diff(gains), np.diff(gains)[0], rtol=1e-3)
    total = sum(paid)
    assert total == pytest.approx(0.95 ** 2, rel=1e-4) and total < 1.0
    for x in np.linspace(0.95, 0.0, 10):  # going back pays nothing, nor does their ball
        assert t(raw((x, 0.0), owner=0), 0, p, 0, False, [], NAN)["advance"][1] == 0.0
    assert t(raw((0.99, 0.0), owner=1), 1, p, 0, False, [], NAN)["advance"][1] == 0.0
    rest = t(raw((1.0, 0.0), owner=-1), 0, p, +1, False, [], NAN)["advance"][1]
    assert total + rest == pytest.approx(rw.ADVANCE_TOTAL) and rw.ADVANCE_TOTAL <= 1.0
    t.reset()
    assert t(raw((0.5, 0.0), owner=0), 0, p, 0, False, [], NAN)["advance"][1] == pytest.approx(0.25)
    t.reset(raw((0.5, 0.0), owner=-1))  # a drill that starts deep: measured from the start
    assert t(raw((0.5, 0.0), owner=0), 0, p, 0, False, [], NAN)["advance"][1] == 0.0
    assert t(raw((0.6, 0.0), owner=0), 0, p, 0, False, [], NAN)["advance"][1] == pytest.approx(0.36 - 0.25)
    assert t(raw((1.0, 0.0), owner=-1), 0, p, +1, False, [], NAN)["advance"][1] == pytest.approx(1 - 0.36)
    assert t(raw((0.5, 0.3), owner=0), 0, p, 0, False, [], NAN)["advance"][1] == 0.0, "wide is farther"


def test_progression_follows_the_possession_memory_and_resets_on_a_change():
    t = rw.RewardTerms()
    p = present(4)
    t(raw((0.0, 0.0), owner=0), 0, p, 0, False, [], NAN)
    # 5.44 m forward while the dribbler is between touches (raw owner -1, memory still ours):
    # held back, then paid on his next touch
    r = t(raw((0.1, 0.0), owner=-1), 0, p, 0, False, [], NAN)
    assert r["progression"][1] == 0.0
    r = t(raw((0.1, 0.0), owner=0), 0, p, 0, False, [], NAN)
    assert r["progression"][1] == pytest.approx(0.002 * 5.44, rel=1e-3)
    r = t(raw((0.3, 0.0), owner=1), 1, p, 0, False, [], NAN)  # they win it
    assert r["progression"][1] == 0.0
    r = t(raw((0.2, 0.0), owner=0), 0, p, 0, False, [], NAN)  # ours again: new baseline
    assert r["progression"][1] == 0.0
    r = t(raw((0.25, 0.0), owner=0), 0, p, 0, False, [], NAN)
    assert r["progression"][1] > 0


def test_progression_pays_a_completed_pass_but_not_a_punt():
    p = present(4)
    for end, paid in ((raw((0.4, 0.0), owner=0), True),            # a teammate receives it
                      (raw((0.4, 0.0), owner=1), False),           # they win it
                      (raw((0.4, 0.0), owner=-1, mode=4), False)):  # it goes out
        t = rw.RewardTerms()
        t(raw((0.0, 0.0), owner=0), 0, p, 0, False, [], NAN)
        flight = sum(t(raw((x, 0.0), owner=-1), 0, p, 0, False, [], NAN)["progression"][1]
                     for x in (0.1, 0.2, 0.3))
        assert flight == 0.0
        r = t(end, 1 if end["ball_owned_team"] == 1 else 0, p, 0, False, [], NAN)["progression"][1]
        assert r == (pytest.approx(0.002 * 0.4 * rw.X_M, rel=1e-3) if paid else 0.0)
        if not paid:  # nothing carried over into the next possession
            t(raw((0.4, 0.0), owner=0), 0, p, 0, False, [], NAN)
            assert t(raw((0.4, 0.0), owner=0), 0, p, 0, False, [], NAN)["progression"][1] == 0.0


def test_attack_fail_only_when_flagged():
    t = rw.RewardTerms()
    p = present(4)
    r = t(raw(), 0, p, 0, False, [], NAN, attack_failed=True)["attack_fail"]
    assert (r[:4] == rw.ATTACK_FAIL_PENALTY).all() and not r[4:].any()
    assert not t(raw(), 0, p, 0, False, [], NAN)["attack_fail"].any()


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


def test_chase_is_potential_based_toward_a_loose_ball():
    t = rw.RewardTerms()
    p = present(4)
    call = lambda r, terminal=False: t(r, 0, p, 0, False, [], NAN, terminal=terminal)["chase"][1]
    gk = (-1.0, 0.0)
    t.reset(raw((0.2, 0.0), owner=-1, ours=(gk, (0.0, 0.0))))       # loose, 10.88 m away
    assert t.phi == pytest.approx(-rw.CHASE_PER_M * 0.2 * rw.X_M)
    closer = call(raw((0.2, 0.0), owner=-1, ours=(gk, (0.1, 0.0))))  # 5.44 m nearer
    assert closer == pytest.approx(rw.CHASE_GAMMA * -rw.CHASE_PER_M * 0.1 * rw.X_M
                                   + rw.CHASE_PER_M * 0.2 * rw.X_M) and closer > 0.02
    away = call(raw((0.2, 0.0), owner=-1, ours=(gk, (0.0, 0.0))))    # and back again
    assert away < 0 and closer + away == pytest.approx(0.0, abs=1e-3), "a loop nets (almost) zero"
    call(raw((0.2, 0.0), owner=-1, ours=((0.2, 0.0), (0.0, 0.0))))  # keeper on the ball
    assert t.phi == pytest.approx(-rw.CHASE_PER_M * 0.2 * rw.X_M), "the keeper doesn't count"
    got = call(raw((0.2, 0.0), owner=0, ours=(gk, (0.19, 0.0))))     # we have it: phi = 0
    assert got > 0 and t.phi == 0.0
    assert call(raw((0.2, 0.0), owner=0, ours=(gk, (0.19, 0.0)))) == 0.0, "nothing while we hold it"
    assert call(raw((0.2, 0.0), owner=-1, mode=4, ours=(gk, (0.0, 0.0)))) == 0.0, "stoppage: phi = 0"
    t.reset(raw((0.2, 0.0), owner=-1, ours=(gk, (0.0, 0.0))))
    end = call(raw((0.5, 0.0), owner=-1, ours=(gk, (0.0, 0.0))), terminal=True)
    assert end == pytest.approx(rw.CHASE_PER_M * 0.2 * rw.X_M), "terminal: phi' = 0"
