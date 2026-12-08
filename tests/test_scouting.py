"""Scout (manager/scouting.py) on fake raw observations; no game engine runs."""

import inspect

import numpy as np
import pytest

from manager.scouting import DANGER_K, DANGER_NAMES, FEATURE_NAMES, Scout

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


def test_width_is_span_not_side():
    # a narrow block (10 m) shifted to one touchline vs a wide block (50 m) around the centre
    narrow = run([raw(their_y_m=np.linspace(15, 25, 10), team=0)] * 300).features()
    wide = run([raw(their_y_m=np.linspace(-25, 25, 10), team=0)] * 300).features()
    assert narrow[IDX["their_width_def"]] == pytest.approx(10.0, abs=1e-3)
    assert wide[IDX["their_width_def"]] == pytest.approx(50.0, abs=1e-3)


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


# --- danger readout -------------------------------------------------------------------------

D = {n: i for i, n in enumerate(DANGER_NAMES)}


def draw(owner=None, xs=None, roles=None, ball_x_m=None, mode=0, us_y_m=None):
    """Right team rows 0-10 at x = xs (m), y spread 7 m apart; KEEPER_ROW is the keeper.
    owner: raw right_team row on the ball (None: nobody). Our team at x = -45 m."""
    xs = np.full(11, 20.0) if xs is None else np.asarray(xs, float)
    r = raw(team=1 if owner is not None else -1, player=owner if owner is not None else -1, mode=mode)
    r["right_team"][:, 0] = xs / SX
    r["right_team"][:, 1] = (np.arange(11) - 5) * 7.0 / SY
    if roles is not None:
        r["right_team_roles"] = np.asarray(roles)
    r["left_team"][:, 0] = -45.0 / SX
    if us_y_m is not None:
        r["left_team"][:, 1] = np.asarray(us_y_m) / SY
    bx = xs[owner] if (owner is not None and ball_x_m is None) else (ball_x_m or 0.0)
    r["ball"] = np.array([bx / SX, 0.0, 0.1])
    return r


def test_danger_ranks_owner_in_our_half():
    xs = np.full(11, 20.0)
    xs[[5, 7, 2]] = (-30.0, -20.0, -10.0)
    roles = np.full(11, 5)
    roles[KEEPER_ROW], roles[5], roles[7] = 0, 9, 8
    steps = ([draw(5, xs, roles)] * 60 + [draw(7, xs, roles)] * 30 + [draw(2, xs, roles)] * 10
             + [draw(None, xs, roles)] * 50)
    ids, f = run(steps).danger()
    assert ids.dtype == np.int64 and f.dtype == np.float32 and f.shape == (DANGER_K, len(DANGER_NAMES))
    assert list(ids) == [5, 7, 2]
    np.testing.assert_allclose(f[:, D["own_half_share"]], [0.6, 0.3, 0.1], atol=1e-6)
    np.testing.assert_allclose(f[:, D["mean_x_m"]], [-30.0, -20.0, -10.0], atol=1e-3)
    assert list(f[:, D["is_forward"]]) == [1.0, 1.0, 0.0]


def test_danger_space_to_nearest_outfield_player():
    xs = np.full(11, 20.0)
    xs[5] = -45.0
    # their player 5 at y = 0; our nearest outfield player (row 5) 4 m away, keeper (row 0) at 0 m
    us_y = np.array([0.0, -40, -35, -30, -25, 4, 25, 30, 35, 40, 45])
    ids, f = run([draw(5, xs, us_y_m=us_y)] * 20).danger()
    assert ids[0] == 5 and f[0, D["space_m"]] == pytest.approx(4.0, abs=1e-3)


def test_danger_keeper_never_ranked():
    xs = np.full(11, 20.0)
    xs[KEEPER_ROW], xs[6] = -40.0, -15.0
    steps = [draw(KEEPER_ROW, xs)] * 200 + [draw(6, xs)] * 5
    ids, _ = run(steps).danger()
    assert KEEPER_ROW not in ids and ids[0] == 6


def test_danger_fewer_than_three_gives_minus_one_rows():
    xs = np.full(11, 20.0)
    xs[4] = -25.0
    ids, f = run([draw(4, xs)] * 30 + [draw(None, xs)] * 30).danger()
    assert list(ids) == [4, -1, -1]
    assert np.all(f[1:] == 0) and np.all(np.isfinite(f))


def test_danger_their_half_counts_for_nothing():
    xs = np.full(11, 20.0)
    # owner in their half; ball already moved into our half (counts for nothing: owner's state)
    steps = [draw(5, xs, ball_x_m=-20.0)] * 50
    ids, f = run(steps).danger()
    assert list(ids) == [-1, -1, -1] and np.all(f == 0)


def test_danger_empty_window_and_restarts():
    import warnings
    xs = np.full(11, 20.0)
    xs[5] = -30.0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for s in (Scout(), run([draw(None, xs)] * 300), run([draw(5, xs, mode=4)] * 300)):
            ids, f = s.danger()
            assert list(ids) == [-1, -1, -1] and np.all(f == 0) and np.all(np.isfinite(f))
