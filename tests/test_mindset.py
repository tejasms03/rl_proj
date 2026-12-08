"""Per-player mindset (engine patch 2026-12-08, FootballEnvCore.set_mindset).

Every player is the game's AI (no agent)."""

import numpy as np
import pytest

import gfootball.env as football_env


def _env(seed=3):
    env = football_env.create_environment(
        "11_vs_11_stochastic", representation="raw", number_of_left_players_agent_controls=0,
        number_of_right_players_agent_controls=0,
        other_config_options={"game_engine_random_seed": seed,
                              "left_team_difficulty": 0.95, "right_team_difficulty": 0.95})
    env.reset()
    return env


def _positions(env, steps):
    out = []
    for _ in range(steps):
        obs, *_ = env.step([])
        out.append(np.asarray(env.unwrapped._env._observation["left_team"]).copy())
    return np.array(out)


def test_rejects_bad_slot():
    env = _env()
    with pytest.raises(ValueError):
        env.unwrapped.set_mindset("left", 11, 0.5)
    env.unwrapped.set_mindset("left", -1, 0.0)  # clear all
    env.close()


def test_removed_mindset_is_inert():
    """Set then removed before any step: same positions as never set."""
    a = _env()
    pa = _positions(a, 300)
    a.close()
    b = _env()
    b.unwrapped.set_mindset("left", 4, 1.0)
    b.unwrapped.set_mindset("left", 4, -1.0)
    pb = _positions(b, 300)
    b.close()
    assert np.array_equal(pa, pb)


def test_mindset_changes_play():
    """Every outfield player at the opposite end of the scale: the match must differ."""
    a = _env()
    pa = _positions(a, 600)
    a.close()
    b = _env()
    for s in range(1, 11):
        b.unwrapped.set_mindset("left", s, 1.0)
    pb = _positions(b, 600)
    b.close()
    assert not np.array_equal(pa, pb)
