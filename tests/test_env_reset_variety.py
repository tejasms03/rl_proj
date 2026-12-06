"""OutfieldEnv.reset() with no seed plays a different game each time, reproducibly."""

import numpy as np

from outfield.env import OutfieldEnv


def _openings(seed, n=4, reseed=True):
    env = OutfieldEnv("academy_3_vs_1_with_keeper", seed=seed, sampler=None, reseed=reseed)
    lengths = []
    for k in range(n):
        obs = env.reset(seed=seed) if k == 0 else env.reset()
        t = 0
        while True:
            a = {h: np.zeros(11, int) for h in obs["masks"]}
            a["power"] = np.zeros(11)
            obs, _, term, trunc, _ = env.step(a)
            t += 1
            if term or trunc or t >= 400:
                break
        lengths.append(t)
    env.close()
    return lengths


def test_games_differ_and_repeat_run_to_run():
    a = _openings(3)
    assert len(set(a)) > 1, a            # not the same game every reset
    assert _openings(3) == a             # same seed, same sequence of games


def test_reseed_off_keeps_the_engine_seed():
    """reseed=False: the behaviour before 2026-12-02, the same game every reset."""
    a = _openings(3, reseed=False)
    assert len(set(a)) == 1, a
