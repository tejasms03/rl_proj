"""Scout (manager/scouting.py) on fake raw observations; no game engine runs."""

import inspect

import numpy as np
import pytest

from manager.scouting import FEATURE_NAMES, Scout

SX, SY = 54.4, 83.6
KEEPER_ROW = 3  # not row 0 on purpose: the keeper must be found by role
IDX = {n: i for i, n in enumerate(FEATURE_NAMES)}


def raw(their_x_m=40.0, their_y_m=None, keeper_x_m=50.0, team=0, player=5, mode=0,
        ball_m=(-10.0, 0.0), ball_dir=(0.0, 0.0), us_x_m=-10.0):
    their_y_m = np.linspace(-25, 25, 10) if their_y_m is None else np.asarray(their_y_m, float)
    right = np.zeros((11, 2))
    roles = np.full(11, 5)
    roles[KEEPER_ROW] = 0
    out = [i for i in range(11) if i != KEEPER_ROW]
    right[out, 0] = their_x_m / SX
    right[out, 1] = their_y_m / SY
    right[KEEPER_ROW] = (keeper_x_m / SX, 0.0)
    left = np.zeros((11, 2))
    left[:, 0] = us_x_m / SX
    left[:, 1] = np.linspace(-0.3, 0.3, 11)
    return {"right_team": right, "right_team_roles": roles, "left_team": left,
            "ball": np.array([ball_m[0] / SX, ball_m[1] / SY, 0.1]),
            "ball_direction": np.array([ball_dir[0], ball_dir[1], 0.0]),
            "ball_owned_team": team, "ball_owned_player": player if team != -1 else -1,
            "game_mode": mode}


def run(steps, window=300):
    s = Scout(window)
    for r in steps:
        s.update(r)
    return s


@pytest.mark.parametrize("x, want", [(40.0, 14.4), (0.0, 54.4)])
def test_height_sign(x, want):
    f = run([raw(their_x_m=x, team=0)] * 300).features()
    assert f[IDX["their_height_def"]] == pytest.approx(want, abs=1e-3)
    assert f[IDX["their_backline_def"]] == pytest.approx(want, abs=1e-3)
    f = run([raw(their_x_m=x, team=1, player=2)] * 300).features()
    assert f[IDX["their_height_att"]] == pytest.approx(want, abs=1e-3)


def test_keeper_excluded_by_role():
    a = run([raw(keeper_x_m=50.0, team=t, player=2) for t in (0, 1) for _ in range(150)])
    b = run([raw(keeper_x_m=-30.0, team=t, player=2) for t in (0, 1) for _ in range(150)])
    np.testing.assert_array_equal(a.features(), b.features())


def test_restart_steps_ignored():
    open_steps = [raw(their_x_m=30.0 - (i % 7), team=(i // 40) % 2, player=2,
                      ball_dir=(0.01, 0.0)) for i in range(300)]
    mixed = []
    for i, r in enumerate(open_steps):
        mixed.append(r)
        if i % 3 == 0:  # restarts with absurd positions, same owner as the open step
            mixed.append({**raw(their_x_m=-50.0, their_y_m=np.full(10, 33.0), team=r["ball_owned_team"],
                                player=2, mode=3, ball_dir=(-0.5, 0.2)), "ball": r["ball"]})
    a, b = run(open_steps, window=1000), run(mixed, window=1000)
    np.testing.assert_allclose(a.features(), b.features(), rtol=1e-6)


def test_no_opponent_possession_is_finite():
    s = run([raw(team=0)] * 300)
    f = s.features()
    assert f.shape == (len(FEATURE_NAMES),) and f.dtype == np.float32
    assert np.all(np.isfinite(f))
    assert f[IDX["their_possession"]] == 0.0
    assert s.valid() is True  # a plain bool: record writes it to JSON
    short = run([raw(team=0)] * 100)
    assert np.all(np.isfinite(short.features())) and not short.valid()
    restarts = run([raw(team=0, mode=2)] * 300)
    assert np.all(np.isfinite(restarts.features())) and not restarts.valid()
    assert np.all(np.isfinite(Scout().features())) and not Scout().valid()


def test_update_takes_only_raw():
    assert list(inspect.signature(Scout.update).parameters) == ["self", "raw"]


def test_press_and_passes():
    # our carrier at x = -30 m (defensive third); one of theirs 2 m away
    ys = np.linspace(-25, 25, 10)
    ys[0] = 2.0 + np.linspace(-0.3, 0.3, 11)[5] * SY
    near = raw(their_x_m=-30.0, their_y_m=ys, team=0, player=5, us_x_m=-30.0)
    f = run([near] * 300).features()
    assert f[IDX["their_press"]] == 1.0 and f[IDX["their_press_high"]] == 1.0
    far = raw(their_x_m=30.0, team=0, player=5, us_x_m=-30.0)
    assert run([far] * 300).features()[IDX["their_press"]] == 0.0
    # their player 2 has the ball at y = 0, then player 4 receives it 15 m away and holds it
    steps = [raw(team=1, player=2, ball_m=(0.0, 0.0))] * 20
    steps += [raw(team=-1, ball_m=(0.0, 7.5))] * 3  # in flight (possession memory keeps 2)
    steps += [raw(team=1, player=4, ball_m=(0.0, 15.0))] * 20
    steps += [raw(team=1, player=6, ball_m=(0.0, 16.0))] * 2  # held < 0.3 s: not a pass
    steps += [raw(team=1, player=4, ball_m=(0.0, 15.0))] * 20
    f = run(steps).features()
    assert f[IDX["their_passes"]] == 1.0
    assert f[IDX["their_pass_len"]] == pytest.approx(15.0, abs=1e-3)


def test_counter_speed():
    # we have the ball, they win it at x = 0 and carry it to x = -20 m within 5 s
    steps = [raw(team=0, ball_m=(0.0, 0.0))] * 50
    steps += [raw(team=1, player=2, ball_m=(-0.4 * i, 0.0)) for i in range(60)]
    f = run(steps).features()
    assert f[IDX["their_counter_speed"]] == pytest.approx(20.0, abs=1e-3)
