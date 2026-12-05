"""CheckpointHook (ppo/rewards.py) on hand-made game states."""

import numpy as np

from ppo.rewards import CheckpointHook


class FakeEnv:
    def __init__(self):
        self.raw_list = [self.raw(-0.5, 0.0, team=0)]

    @staticmethod
    def raw(x, y, team, score=(0, 0)):
        return {"ball": np.array([x, y, 0.1]), "ball_owned_team": team, "score": list(score)}


def step(hook, env, raw, present=None):
    prev = env.raw_list
    env.raw_list = [raw]
    obs = {"present": np.ones(11, bool) if present is None else present}
    return hook(env, prev, obs, {})


def test_rings_pay_once_and_goal_pays_the_rest():
    env, h = FakeEnv(), CheckpointHook()
    h.reset(env)
    # radii 0.99, 0.901, 0.812, ...: ball 0.85 from goal is inside the first two rings
    r = step(h, env, env.raw(0.15, 0.0, team=0))
    assert np.allclose(r, 0.2)
    # back out and in again: already collected, nothing
    step(h, env, env.raw(-0.5, 0.0, team=0))
    assert np.allclose(step(h, env, env.raw(0.15, 0.0, team=0)), 0.0)
    # the other team on the ball near our target goal: nothing
    assert np.allclose(step(h, env, env.raw(0.9, 0.0, team=1)), 0.0)
    # goal: the 8 rings left
    assert np.allclose(step(h, env, env.raw(0.0, 0.0, team=-1, score=(1, 0))), 0.8)
    assert h.collected == 10


def test_episode_total_is_one_and_absent_get_nothing():
    env, h = FakeEnv(), CheckpointHook()
    h.reset(env)
    present = np.ones(11, bool)
    present[5] = False
    total = np.zeros(11)
    for x in np.linspace(-0.5, 0.95, 30):
        total += step(h, env, env.raw(x, 0.0, team=0), present)
    total += step(h, env, env.raw(0.0, 0.0, team=-1, score=(1, 0)), present)
    assert np.isclose(total[0], 1.0) and total[5] == 0.0
    h.reset(env)
    assert h.collected == 0
