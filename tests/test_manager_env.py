"""ManagerEnv (plan step 13): one full match with a tactic switch at every decision."""

import numpy as np
import pytest

from manager.env import MIN_GAP, N_TACTICS, OBS_SIZE, WINDOW, ManagerEnv
from outfield.env import instructions as ins


@pytest.fixture(scope="module")
def match():
    env = ManagerEnv("11_vs_11_stochastic", seed=3, switch_cost=0.0, shot_w=0.0)
    obs = env.reset(seed=3)
    rows = []
    k = 0
    while True:
        k = (k + 1) % N_TACTICS
        obs, r, term, trunc, info = env.step({"tactic": np.array([k])})
        rows.append((k, obs, float(r["score"][0]), term, trunc, info))
        if term or trunc:
            break
    env.close()
    return rows


def test_shapes(match):
    for _, obs, *_ in match:
        assert obs["actor"].shape == (1, OBS_SIZE) and obs["actor"].dtype == np.float32
        assert obs["masks"]["tactic"].shape == (1, N_TACTICS) and obs["masks"]["tactic"].all()
        assert np.isfinite(obs["actor"]).all()


def test_decision_gaps(match):
    dts = [float(info["dt"][0]) for *_, info in match]
    assert all(d <= WINDOW for d in dts)
    assert all(d >= MIN_GAP for d in dts[:-1])
    assert sum(dts) == 3001  # a full match (tactic_check reports 3001 steps)


def test_goal_rewards_sum_to_result(match):
    # shot weight and switch cost are 0 here: rewards = goals per window + result at the end
    *_, last = match
    s = last[5]["score"]
    total = sum(r for _, _, r, *_ in match)
    assert total == pytest.approx((s[0] - s[1]) + np.sign(s[0] - s[1]))


def test_tactic_reaches_players(match):
    for k, *_, info in match:
        assert info["plan"] == ins.PRESETS[k]


def test_ends_once(match):
    flags = [(t or tr) for *_, t, tr, _ in match]
    assert flags[-1] and not any(flags[:-1])
